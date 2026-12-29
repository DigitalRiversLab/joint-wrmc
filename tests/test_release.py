"""Regression tests for the Confluence entry points and diagnostic products."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
import pytest
from jinja2 import Environment, StrictUndefined

from joint_wrmc import JointWRMCModuleConfig, __version__
from joint_wrmc.cli import _parse_indices
from joint_wrmc.corridors import load_sword_basin_meta
from joint_wrmc.gaps import adaptive_log_width, bracketed_log_width
from joint_wrmc.io_nc import FLOAT_FILL, read_reach_swot_nc
from joint_wrmc.node_wrmc import _detect_whole_pass_node_blunders
from joint_wrmc.pipeline import _build_corridor_arrays, _solve_full_corridor_with_chunking, process_basin
from joint_wrmc.quality import Quality, corridor_quality

from .basin import TRUE_SLOPE, make_synthetic_basin


def corridor(tmp_path, n=6):
    idir, _, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=n)
    ids = entry["reach_id"]
    swot = {rid: read_reach_swot_nc(idir / "swot" / f"{rid}_SWOT.nc", rid) for rid in ids}
    meta = load_sword_basin_meta(idir / "sword" / entry["sword"], ids)
    return _build_corridor_arrays(ids, swot, meta)[0]


@pytest.mark.parametrize("max_len", [64, 5])
def test_datum_invariance_with_empty_rows(tmp_path, max_len):
    data = corridor(tmp_path, 9)
    data.wse[[0, 2, 3, 8]] = np.nan
    data.width[:] = np.nan
    data.p_width[:] = 140.0
    cfg = replace(JointWRMCModuleConfig.strict(), max_corridor_len=max_len, corridor_overlap=1)
    a = _solve_full_corridor_with_chunking(data, cfg)
    b = _solve_full_corridor_with_chunking(replace(data, wse=data.wse + 300, p_wse=data.p_wse + 300), cfg)
    np.testing.assert_allclose(b["wse_pred"] - a["wse_pred"], 300, atol=1e-7, rtol=0)
    np.testing.assert_allclose(b["slope_pred"], a["slope_pred"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(a["width_pred"], 140.0, atol=1e-6)
    data.wse[:] = np.nan
    prior = _solve_full_corridor_with_chunking(data, cfg)
    np.testing.assert_allclose(prior["wse_pred"][:, 0], data.p_wse, atol=1e-6)


@pytest.mark.parametrize("max_len", [64, 5])
def test_slope_needs_two_observed_reaches(tmp_path, max_len):
    """WSE falls 1.5e-4 between reaches; SWOT's slope and SWORD's are set apart from it to show which was used."""
    fall, swot, sword = 1.5e-4, 3e-4, 2e-4
    data = corridor(tmp_path, 9)
    data.slope[:] = np.nan
    data.slope2[:] = swot
    data.p_slope[:] = sword
    cfg = replace(JointWRMCModuleConfig.strict(), max_corridor_len=max_len, corridor_overlap=1)

    def slope(observed, **changes):
        keep = np.isin(np.arange(9), observed)[:, None]
        d = replace(data, wse=np.where(keep, data.wse, np.nan), **changes)
        return np.median(_solve_full_corridor_with_chunking(d, cfg)["slope_pred"], axis=1)

    np.testing.assert_allclose(slope(range(9)), fall, rtol=0.1)
    np.testing.assert_allclose(slope([4]), swot, rtol=1e-6)
    np.testing.assert_allclose(slope([4], slope2=np.full_like(data.slope2, np.nan)), sword, rtol=1e-6)
    # Short chunks see only one of the two reaches each, so neither chunk has a slope.
    np.testing.assert_allclose(slope([1, 7]), fall if max_len == 64 else swot, rtol=0.1)
    dam = np.where(np.arange(9) == 4, 1, 0)
    np.testing.assert_allclose(slope([1, 7], obstr_type=dam), swot, rtol=1e-6)


def test_lone_observed_reach_keeps_measured_slope_after_node_feedback(tmp_path):
    idir, odir, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=6)
    lone = entry["reach_id"][3]
    for rid in entry["reach_id"]:
        if rid != lone:
            with nc.Dataset(idir / "swot" / f"{rid}_SWOT.nc", "r+") as ds:
                ds["reach/wse"][:] = FLOAT_FILL
                ds["node/wse"][:] = FLOAT_FILL
    out = {}
    stats = process_basin(entry, idir, odir, JointWRMCModuleConfig.strict(), dry_run=True, collect=out)
    assert stats["n_node_feedback"] == 1
    assert np.nanmedian(out[lone]["slope"]) == pytest.approx(TRUE_SLOPE, rel=0.2)


def test_flood_rescue_requires_corroboration():
    h = np.full((10, 35), 50.0)
    h[:, 12] += 8
    prior = np.full(35, 50.0)
    args = (h, np.isfinite(h), h[:, 0], np.arange(35))
    assert _detect_whole_pass_node_blunders(*args, prior)[12]
    prior[12] += 8
    assert not _detect_whole_pass_node_blunders(*args, prior)[12]
    h[:, 12] += np.linspace(-5, 5, 10)
    assert _detect_whole_pass_node_blunders(*args, prior)[12]


def test_wqi_physical_scales():
    height = np.arange(5, dtype=float)
    residual = np.array([-1, -1, 0, 1, 1]) / 1.4826
    raw = SimpleNamespace(wse=height + 0.25 * residual + 1.0, width=np.exp(0.15 * residual))
    st = dict(rd=raw, wse_new=height, wse_std=np.full(5, 0.5), wse_pb=np.ones(5), width_new=np.ones(5))
    good, empty = corridor_quality([st, dict(st, wse_new=np.full(5, np.nan))])
    assert good.cor_snr == 4
    np.testing.assert_allclose([good.q_corr, good.q_h, good.q_w, good.wqi], 0.5)
    assert empty.label == "unknown"
    assert [Quality(x).label for x in (0.1, 0.30, 0.50)] == ["low", "medium", "high"]


def test_bracketed_width_ignores_edges_dams_and_long_gaps(tmp_path):
    d = corridor(tmp_path, 10)
    observed = np.zeros_like(d.width, dtype=bool)
    observed[[1, 8], 0] = True
    observed[[0, 8], 1] = True
    joint = np.ones_like(d.width)
    blend = adaptive_log_width(joint, joint + 1, observed, d.reach_q, d.dark_frac, d.obs_frac_n)
    final = bracketed_log_width(d, observed, joint, blend)
    np.testing.assert_allclose(final[2:8, 0], 1.4)
    np.testing.assert_allclose(final[[0, 1, 8, 9], 0], 1.0)
    np.testing.assert_allclose(final[:, 1:], 1.0)
    d.obstr_type[5] = 1
    np.testing.assert_allclose(bracketed_log_width(d, observed, joint, blend), joint)


def test_gap_support_chunking_and_separation(tmp_path):
    d = corridor(tmp_path, 9)
    d.wse[:, [0, -1]] = np.nan
    d.wse[1] = np.nan
    d.width[2] = np.nan
    d.width[3, 9] = np.nan
    cfg = replace(JointWRMCModuleConfig.strict(), max_corridor_len=6, corridor_overlap=2)
    default = _solve_full_corridor_with_chunking(d, cfg)
    result = _solve_full_corridor_with_chunking(d, replace(cfg, gap_diagnostics=True))
    assert "gaps" not in default
    gaps = result["gaps"]
    for name in ("wse", "width"):
        np.testing.assert_array_equal(result[name + "_pred"], default[name + "_pred"])
        valid = np.isfinite(gaps[name])
        assert valid[4, 12] and not valid[:, [20, 21]].any()
        assert not valid[np.isfinite(getattr(d, name))].any()
        assert (gaps[name + "_lo"][valid] < gaps[name][valid]).all()
        assert (gaps[name + "_hi"][valid] > gaps[name][valid]).all()
    assert not np.isfinite(gaps["wse"][1]).any()
    assert not np.isfinite(gaps["width"][2]).any()
    assert not np.isfinite(gaps["wse"][:, [0, -1]]).any()
    assert np.isfinite(gaps["width"][3, 9])


def test_strict_default_dry_run_and_diagnostics(tmp_path):
    idir, odir, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=6)
    files = {f: f.read_bytes() for f in (idir / "swot").glob("*.nc")}
    cmd = [sys.executable, "-m", "joint_wrmc", "--input-dir", str(idir), "--output-dir", str(odir),
           "-j", "basin.json", "-i", "-256", "--gap-diagnostics"]
    env = dict(os.environ, AWS_BATCH_JOB_ARRAY_INDEX="0")
    dry = subprocess.run(cmd + ["--dry-run"], env=env, check=True, text=True, capture_output=True)
    assert "node_feedback=6 " in dry.stdout
    assert not list(odir.iterdir())
    assert all(f.read_bytes() == raw for f, raw in files.items())
    expected = {}
    process_basin(entry, idir, odir, JointWRMCModuleConfig.strict(), dry_run=True, collect=expected, collect_nodes=True)
    subprocess.run(cmd, env=env, check=True)
    for rid in entry["reach_id"]:
        with nc.Dataset(odir / f"{rid}_prediagnostics.nc") as ds:
            assert ds.module_version == __version__
            assert json.loads(ds.config_json)["output_policy"] == "valid"
            g = ds["wrmc"]
            assert g.wqi_class in {"low", "medium", "high"}
            assert float(g["wqi"][...]) == pytest.approx(expected[rid]["wqi"])
            for name in ("wse", "width"):
                assert np.ma.is_masked(g[f"{name}_denoised"][12])
                assert g["gaps"][name + "_lo"][12] < g["gaps"][name][12] < g["gaps"][name + "_hi"][12]
                assert np.ma.is_masked(g["gaps"][name][21])
        with nc.Dataset(idir / "swot" / f"{rid}_SWOT.nc") as ds:
            for key, path in [("wse", "reach/wse"), ("slope", "reach/slope2"), ("width", "reach/width"),
                              ("node_wse", "node/wse"), ("node_width", "node/width")]:
                np.testing.assert_allclose(np.ma.filled(ds[path][:], np.nan), expected[rid][key], equal_nan=True)


def test_indices_and_config(monkeypatch, tmp_path):
    monkeypatch.delenv("AWS_BATCH_JOB_ARRAY_INDEX", raising=False)
    with pytest.raises(ValueError):
        _parse_indices("-256", 1)
    with pytest.raises(ValueError):
        _parse_indices("2-1", 4)
    assert list(_parse_indices("1-6", 3)) == [1, 2]
    p = tmp_path / "override.json"
    p.write_text('{"w_coupling_gain": 0.2}')
    cfg = JointWRMCModuleConfig.from_file(p, base=JointWRMCModuleConfig.strict())
    assert cfg.node_method == "wrmc" and cfg.w_coupling_gain == 0.2
    p.write_text('{"typo": true}')
    with pytest.raises(ValueError, match="Unknown config keys"):
        JointWRMCModuleConfig.from_file(p)


@pytest.mark.parametrize("args", [{}, {"config_file": "/test/options.yml", "w_coupling_gain": 0.0}])
def test_slurm_template(args):
    path = Path(__file__).parents[1] / "confluence_patches" / "joint_wrmc.sh.j2"
    tpl = Environment(undefined=StrictUndefined).from_string(path.read_text())
    script = tpl.render(module=args, container_cmd=dict(run="apptainer", bind="--bind"),
                        mnt_dir="/data", sif_dir="/images", optional_binds=[])
    prefix = """set -e
SLURM_ARRAY_TASK_ID=1
OFFSET=2
INDEX_RANGE=3
MAX_LIMIT=7
cfl_unit() { echo "$@"; }
"""
    output = subprocess.run(["bash"], input=prefix + script, text=True, check=True, capture_output=True)
    lines = output.stdout.splitlines()
    assert len(lines) == 2
    for idx, line in enumerate(lines, 5):
        assert f"{idx} apptainer run" in line and f"joint_wrmc.sif -j basin.json -i {idx}" in line
        assert ("--config /app/config.yml --w-coupling-gain 0.0" in line) == bool(args)
