"""Unit and real-Confluence-basin integration tests for the Asymmetric Joint-WRMC module."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest

from joint_wrmc.config import JointWRMCModuleConfig
from joint_wrmc.corridors import SwordReachMeta, chunk_long_corridor, partition_basin_into_corridors
from joint_wrmc.io_nc import FLOAT_FILL
from joint_wrmc.pipeline import process_basin

from .basin import BLUNDER_CELLS, NODES_PER_REACH, TRUE_SLOPE, make_synthetic_basin


def test_corridor_partition_and_chunking():
    # Mainstem 1->2->3->4 plus tributary 10->3 plus isolated singleton 99
    def _m(rid, d, f, up, dn):
        return SwordReachMeta(rid, d, 10.0, 50.0, 100.0, 1e-4, f, 0, 0, 1, 0, 1, up, dn)

    meta = {
        1: _m(1, 40.0, 500.0, [], [2]),
        2: _m(2, 30.0, 600.0, [1], [3]),
        3: _m(3, 20.0, 1000.0, [2, 10], [4]),
        4: _m(4, 10.0, 1100.0, [3], []),
        10: _m(10, 25.0, 200.0, [], [3]),
        99: _m(99, 50.0, 50.0, [], []),
    }
    cors = partition_basin_into_corridors(meta, [1, 2, 3, 4, 10, 99])
    flat = [r for c in cors for r in c]
    assert sorted(flat) == [1, 2, 3, 4, 10, 99]
    assert [1, 2, 3, 4] in cors
    assert [10] in cors
    assert [99] in cors

    slices = chunk_long_corridor(list(range(130)), max_len=64, overlap=8)
    assert slices[0] == (0, 64)
    assert slices[-1][1] == 130
    for a, b in zip(slices[:-1], slices[1:]):
        assert a[1] - b[0] >= 8


def test_synthetic_basin_denoising_ice_blunder_and_slopes(tmp_path):
    in_dir, out_dir, entry, WSE_true, W_true = make_synthetic_basin(tmp_path, n_reaches=12, nt=40)
    cfg = JointWRMCModuleConfig()
    stats = process_basin(entry, in_dir, out_dir, cfg)
    assert stats["n_processed"] == 12
    assert stats["n_corridors"] == 1

    rids = entry["reach_id"]
    wse_out = np.zeros((12, 40))
    wid_out = np.zeros((12, 40))
    slp_out = np.zeros((12, 40))
    slp2_out = np.zeros((12, 40))

    for i, rid in enumerate(rids):
        with nc.Dataset(str(in_dir / "swot" / f"{rid}_SWOT.nc"), "r") as ds:
            rg = ds.groups["reach"]
            wse_out[i] = np.ma.filled(rg.variables["wse"][:], FLOAT_FILL)
            wid_out[i] = np.ma.filled(rg.variables["width"][:], FLOAT_FILL)
            slp_out[i] = np.ma.filled(rg.variables["slope"][:], FLOAT_FILL)
            slp2_out[i] = np.ma.filled(rg.variables["slope2"][:], FLOAT_FILL)
            dxa_out = np.ma.filled(rg.variables["d_x_area"][:], FLOAT_FILL)
            # Ice timestamps t=20, 21 MUST be NetCDF fill (never estimated during ice!)
            for t_ice in (20, 21):
                assert wse_out[i, t_ice] == FLOAT_FILL
                assert wid_out[i, t_ice] == FLOAT_FILL
                assert slp_out[i, t_ice] == FLOAT_FILL
                assert dxa_out[t_ice] == FLOAT_FILL
            # Node ice timestamps also fill
            ng = ds.groups["node"]
            assert np.all(np.ma.filled(ng.variables["wse"][:, 20], FLOAT_FILL) == FLOAT_FILL)

        # Verify backward-compatible prediagnostics output + /wrmc group
        pd_path = out_dir / f"{rid}_prediagnostics.nc"
        assert pd_path.is_file()
        with nc.Dataset(str(pd_path), "r") as pds:
            assert "reach" in pds.groups and "node" in pds.groups and "wrmc" in pds.groups
            assert "wse_denoised" in pds.groups["wrmc"].variables
            assert pds.groups["reach"].variables["ice_clim_f"][20] == 1
            assert pds.groups["reach"].variables["ice_clim_f"][21] == 1

    # Check open-water accuracy, blunder rejection, dark-water width rescue (t=10), gap fill (t=12)
    open_t = [t for t in range(40) if t not in (20, 21)]
    assert np.mean(np.abs(wse_out[:, open_t] - WSE_true[:, open_t])) < 0.15
    blunder_err = [abs(wse_out[bi, bt] - WSE_true[bi, bt]) for bi, bt in BLUNDER_CELLS]
    assert np.mean(blunder_err) < 0.25, f"reach-specific 3.5 m blunders not rejected: {np.round(blunder_err, 3)}"
    assert np.mean(np.abs(wse_out[:, 12] - WSE_true[:, 12])) < 0.25  # missing gap repaired!
    rel_w_dark = np.mean(np.abs(wid_out[:, 10] - W_true[:, 10]) / W_true[:, 10])
    assert rel_w_dark < 0.12  # -65% dark-water width drop rescued!

    # Monotonic downhill WSE & strictly positive updated slopes == slope2
    diffs = np.diff(wse_out[:, open_t], axis=0)
    assert np.all(diffs <= 1e-6)
    assert np.all(slp_out[:, open_t] > 1e-6)
    assert np.allclose(slp_out[:, open_t], slp2_out[:, open_t])


def _run_small_and_chunked(tmp_path: Path, n_reaches: int):
    """Ensure singleton (N=1), MetroMan sets (N=2,3), and >64 chunked corridors all run cleanly."""
    in_dir, out_dir, entry, WSE_true, _ = make_synthetic_basin(tmp_path, n_reaches=n_reaches, nt=25, with_ice=False, with_blunders=False)
    stats = process_basin(entry, in_dir, out_dir, JointWRMCModuleConfig())
    assert stats["n_processed"] == n_reaches
    rid0 = entry["reach_id"][0]
    with nc.Dataset(str(in_dir / "swot" / f"{rid0}_SWOT.nc"), "r") as ds:
        wse0 = np.ma.filled(ds.groups["reach"].variables["wse"][:], np.nan)
        assert np.all(np.isfinite(wse0))
        assert np.mean(np.abs(wse0 - WSE_true[0])) < 0.25


@pytest.mark.parametrize("n_reaches", [1, 2, 3, 75])
def test_small_and_chunked_corridors(tmp_path, n_reaches):
    _run_small_and_chunked(tmp_path, n_reaches)


def test_prefilters_and_output_policies(tmp_path):
    in_dir, out_dir, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=12, nt=40)
    rids = entry["reach_id"]
    bit = JointWRMCModuleConfig().target_bit_reach & -JointWRMCModuleConfig().target_bit_reach
    with nc.Dataset(str(in_dir / "swot" / f"{rids[2]}_SWOT.nc"), "a") as ds:
        v = ds.groups["reach"].variables["reach_q_b"]
        a = np.array(v[:])
        a[7] = bit  # one bad-quality-bit observation on reach 2 at t=7
        v[:] = a

    def run(**kw):
        col = {}
        process_basin(entry, in_dir, out_dir, JointWRMCModuleConfig(**kw), dry_run=True, collect=col)
        return col

    # Default: everything written, including the pass with no raw value (t=12)
    col = run()
    assert np.isfinite(col[rids[2]]["wse"][7]) and np.isfinite(col[rids[0]]["wse"][12])

    # "observed": flagged obs is re-estimated, empty pass stays fill
    col = run(prefilter_reach_q_b=True, output_policy="observed")
    assert np.isfinite(col[rids[2]]["wse"][7])
    assert np.isnan(col[rids[0]]["wse"][12]) and np.isnan(col[rids[0]]["width"][12])

    # "valid": flagged obs and empty pass both fill; other reaches at t=7 untouched
    col = run(prefilter_reach_q_b=True, output_policy="valid")
    assert np.isnan(col[rids[2]]["wse"][7]) and np.isnan(col[rids[2]]["width"][7])
    assert np.isfinite(col[rids[3]]["wse"][7])
    assert np.isnan(col[rids[0]]["wse"][12])

    # Reach exclusion: SWORD widths are 150 + 15*i, so reaches 0-1 fall below 170 m
    col = run(exclude_narrow_reaches=True, prior_reach_width_min_m=170.0)
    for r in rids[:2]:
        assert np.all(np.isnan(col[r]["wse"])) and np.all(np.isnan(col[r]["width"]))
    assert np.isfinite(col[rids[5]]["wse"][0])

    # A reach whose observations are all gross blunders (> 50 m off) is written as fill, not fabricated
    with nc.Dataset(str(in_dir / "swot" / f"{rids[6]}_SWOT.nc"), "a") as ds:
        v = ds.groups["reach"].variables["wse"]
        a = np.ma.filled(v[:], FLOAT_FILL).astype(float)
        v[:] = np.where(a != FLOAT_FILL, a + 200.0, a)
    col = run()
    assert np.all(np.isnan(col[rids[6]]["wse"])) and np.all(np.isnan(col[rids[6]]["width"]))
    assert np.isfinite(col[rids[5]]["wse"][0]) and np.isfinite(col[rids[7]]["wse"][0])

    # Written file: blanked reach timestamps are blanked at node level too (no raw node widths left behind)
    process_basin(entry, in_dir, out_dir, JointWRMCModuleConfig(prefilter_reach_q_b=True, output_policy="valid"))
    with nc.Dataset(str(in_dir / "swot" / f"{rids[2]}_SWOT.nc")) as ds:
        assert np.ma.filled(ds.groups["reach"].variables["wse"][:], FLOAT_FILL)[7] == FLOAT_FILL
        for v in ("wse", "width"):
            assert np.all(np.ma.filled(ds.groups["node"].variables[v][:, 7], FLOAT_FILL) == FLOAT_FILL), v
        assert np.ma.filled(ds.groups["reach"].variables["wse"][:], FLOAT_FILL)[8] != FLOAT_FILL


def test_slope_sources(tmp_path):
    """measured keeps SWOT slopes where measured; node recovers the node-profile slope better than raw slope2."""
    in_dir, out_dir, entry, _, _ = make_synthetic_basin(tmp_path)
    rids = entry["reach_id"]

    def run(src):
        col = {}
        stats = process_basin(entry, in_dir, out_dir, JointWRMCModuleConfig(slope_source=src), dry_run=True, collect=col)
        return col, stats

    raw = {}
    for rid in rids:
        with nc.Dataset(str(in_dir / "swot" / f"{rid}_SWOT.nc")) as ds:
            rg = ds.groups["reach"]
            raw[rid] = {k: np.ma.filled(rg.variables[k][:], np.nan).astype(float) for k in ("slope", "slope2")}
            raw[rid]["ice"] = (np.ma.filled(rg.variables["ice_clim_f"][:], 0) > 1) | (np.ma.filled(rg.variables["ice_dyn_f"][:], 0) > 0)

    col_m, _ = run("measured")
    for rid in rids:
        c, r = col_m[rid], raw[rid]
        meas = np.isfinite(r["slope2"]) & ~r["ice"] & ~c["gross"]
        assert np.allclose(c["slope"][meas], r["slope2"][meas]) and np.allclose(c["slope1"][meas], r["slope"][meas])
        assert np.all(np.isnan(c["slope"][r["ice"]]))
        assert np.all(np.isfinite(c["slope"][~r["ice"]]) & (c["slope"][~r["ice"]] > 0))

    col_n, stats = run("node")
    assert stats["n_node_slope"] == len(rids), stats
    err_node, err_raw = [], []
    for rid in rids:
        c, r = col_n[rid], raw[rid]
        ok = ~r["ice"] & np.isfinite(r["slope2"])
        assert np.all(np.isfinite(c["slope"][~r["ice"]]) & (c["slope"][~r["ice"]] > 0))
        assert np.allclose(c["slope"], c["slope1"], equal_nan=True)
        err_node.append(np.abs(c["slope"][ok] - TRUE_SLOPE))
        err_raw.append(np.abs(r["slope2"][ok] - 1.5e-4))
    mae_node, mae_raw = float(np.mean(np.concatenate(err_node))), float(np.mean(np.concatenate(err_raw)))
    assert mae_node < 0.6 * mae_raw, (mae_node, mae_raw)


def test_node_quality_masking(tmp_path):
    """Nodes that fail the prediagnostics node flags, or sit far off the node profile, are written as fill."""
    in_dir, out_dir, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=4, nt=40, with_ice=False, with_blunders=False)
    rid = entry["reach_id"][1]
    path = in_dir / "swot" / f"{rid}_SWOT.nc"
    with nc.Dataset(str(path), "r+") as ds:
        ng = ds.groups["node"]
        ng.variables["dark_frac"][1, 5] = 0.9                      # dark water
        ng.variables["node_q_b"][0, 6] = 1 << 23                   # a target_bit_node bit
        ng.variables["xtrk_dist"][4, 7] = 70000.0                  # far range
        ng.variables["wse"][3, 8] = ng.variables["wse"][3, 8] + 10.0  # gross outlier
    assert (1 << 23) & JointWRMCModuleConfig().target_bit_node
    process_basin(entry, in_dir, out_dir, JointWRMCModuleConfig())
    with nc.Dataset(str(path)) as ds:
        out = np.ma.filled(ds.groups["node"].variables["wse"][:], FLOAT_FILL)
        w_out = np.ma.filled(ds.groups["node"].variables["width"][:], FLOAT_FILL)
    for k, t in ((1, 5), (0, 6), (4, 7), (3, 8)):
        assert out[k, t] == FLOAT_FILL, (k, t)
    for k, t in ((1, 5), (0, 6), (4, 7)):
        assert w_out[k, t] == FLOAT_FILL, (k, t)
    # the other nodes of those passes are kept
    for t in (5, 6, 7, 8):
        assert np.sum(out[:, t] != FLOAT_FILL) == NODES_PER_REACH - 1, t
    # without the QC the flagged nodes are written
    in2, out2, entry2, _, _ = make_synthetic_basin(tmp_path / "noqc", n_reaches=4, nt=40, with_ice=False, with_blunders=False)
    p2 = in2 / "swot" / f"{rid}_SWOT.nc"
    with nc.Dataset(str(p2), "r+") as ds:
        ds.groups["node"].variables["dark_frac"][1, 5] = 0.9
    process_basin(entry2, in2, out2, JointWRMCModuleConfig(node_apply_quality_flags=False, node_outlier_m=0.0))
    with nc.Dataset(str(p2)) as ds:
        assert np.ma.filled(ds.groups["node"].variables["wse"][:], FLOAT_FILL)[1, 5] != FLOAT_FILL

    # Regression test: corrupted partial-pass reach WSE (+4m) & width (3x) must NOT shift/crush clean nodes,
    # while a whole-pass node blunder (-14m on all nodes) MUST be blanked.
    in3, out3, entry3, _, _ = make_synthetic_basin(tmp_path / "nodeshift", n_reaches=4, nt=40, with_ice=False, with_blunders=False)
    p3 = in3 / "swot" / f"{rid}_SWOT.nc"
    with nc.Dataset(str(p3), "r+") as ds:
        raw_nh_t10 = np.ma.filled(ds.groups["node"].variables["wse"][:, 10], np.nan).astype(float).copy()
        raw_nw_t10 = np.ma.filled(ds.groups["node"].variables["width"][:, 10], np.nan).astype(float).copy()
        # Corrupt reach-only WSE (+4m) and width (3x) on t=10 while keeping nodes clean
        ds.groups["reach"].variables["wse"][10] = float(ds.groups["reach"].variables["wse"][10]) + 4.0
        ds.groups["reach"].variables["width"][10] = float(ds.groups["reach"].variables["width"][10]) * 3.0
        # Inject a whole-pass node blunder (-14m on every node) on t=15
        ds.groups["node"].variables["wse"][:, 15] = np.ma.filled(ds.groups["node"].variables["wse"][:, 15], np.nan) - 14.0
    process_basin(entry3, in3, out3, JointWRMCModuleConfig())
    with nc.Dataset(str(p3)) as ds:
        nh_out = np.ma.filled(ds.groups["node"].variables["wse"][:], FLOAT_FILL)
        nw_out = np.ma.filled(ds.groups["node"].variables["width"][:], FLOAT_FILL)
    # Clean nodes at t=10 must stay within 0.35m of raw (not shifted by -4m) and width uncrushed
    assert np.all(nh_out[:, 10] != FLOAT_FILL)
    assert np.max(np.abs(nh_out[:, 10] - raw_nh_t10)) < 0.35, np.max(np.abs(nh_out[:, 10] - raw_nh_t10))
    assert np.allclose(nw_out[:, 10], raw_nw_t10, rtol=1e-4)
    # Whole-pass -14m blunder at t=15 must be blanked on both WSE and width
    assert np.all(nh_out[:, 15] == FLOAT_FILL)
    assert np.all(nw_out[:, 15] == FLOAT_FILL)


def test_hierarchical_node_wrmc(tmp_path):
    """v3 Hierarchical Corridor -> Node Joint-WRMC + Stage-3 Node->Reach feedback:
    rescues narrow/dark-water nodes, removes whole-pass & static-node blunders, enforces
    strict downhill monotonicity (zero flat PAVA plateaus), gates zero-node passes on /node/*
    while keeping full open-water /reach/* feedback, and blanks ice & sparse nodes.
    """
    in_dir, out_dir, entry, _, _ = make_synthetic_basin(tmp_path, n_reaches=6, nt=45, with_ice=True, with_blunders=True)
    rid = entry["reach_id"][2]
    path = in_dir / "swot" / f"{rid}_SWOT.nc"

    with nc.Dataset(str(path), "r+") as ds:
        ng = ds.groups["node"]
        raw_nh = np.ma.filled(ng.variables["wse"][:], np.nan).astype(float).copy()
        raw_nw = np.ma.filled(ng.variables["width"][:], np.nan).astype(float).copy()
        # Narrow reach (p_width = 45 m < 70 m prediagnostics cutoff) -> rescued by node_wrmc!
        ng.variables["p_width"][:, :] = 45.0
        # Inject dark-water width collapse (0.35x) on t=10..13 (moderate dark=0.65 -> kept in fit & rescued)
        ng.variables["dark_frac"][:, 10:14] = 0.65
        ng.variables["width"][:, 10:14] = raw_nw[:, 10:14] * 0.35
        # Single-node +15m blunder at (2, 11)
        ng.variables["wse"][2, 11] = raw_nh[2, 11] + 15.0
        # Whole-pass +12m layover blunder across ALL nodes at t=14 -> must be zeroed & gated out on /node/*
        ng.variables["wse"][:, 14] = raw_nh[:, 14] + 12.0
        # Sparse node 0 (< 5 usable observations) -> must be blanked on output
        ng.variables["wse"][0, 3:] = FLOAT_FILL
        ng.variables["width"][0, 3:] = FLOAT_FILL
        # Zero-node pass t=25 -> gated out on /node/* (pass support gate), reconstructed on /reach/*!
        ng.variables["wse"][:, 25] = FLOAT_FILL
        ng.variables["width"][:, 25] = FLOAT_FILL
        # Partial-swath pass t=26 (1 of 4 supported nodes missing, 3 observed >= 3) -> cleanly reconstructed!
        ng.variables["wse"][1:2, 26] = FLOAT_FILL
        ng.variables["width"][1:2, 26] = FLOAT_FILL
        ice_reach = (np.ma.filled(ds.groups["reach"].variables["ice_clim_f"][:], 0) > 1) | (
            np.ma.filled(ds.groups["reach"].variables["ice_dyn_f"][:], 0) > 0
        )

    cfg = JointWRMCModuleConfig(
        node_method="wrmc", node_output_policy="reach", node_min_nodes=4, lam_t_shared=3.5, lam_t_priv=5.6
    )
    process_basin(entry, in_dir, out_dir, cfg)

    with nc.Dataset(str(path), "r") as ds:
        ng = ds.groups["node"]
        rg = ds.groups["reach"]
        nh_out = np.ma.filled(ng.variables["wse"][:], FLOAT_FILL)
        nw_out = np.ma.filled(ng.variables["width"][:], FLOAT_FILL)
        dxa_out = np.ma.filled(ng.variables["d_x_area"][:], FLOAT_FILL)
        rh_out = np.ma.filled(rg.variables["wse"][:], FLOAT_FILL)

    # 1. Sparse node 0 (< 5 obs) must be completely blanked
    assert np.all(nh_out[0] == FLOAT_FILL) and np.all(nw_out[0] == FLOAT_FILL)
    # 2. Narrow nodes 1..M-1 rescued on clean observed & partial-swath passes (t=26), while 0-node t=25
    #    and whole-pass blunder t=14 are gated out on /node/* yet smoothly filled on /reach/*
    assert np.all(nh_out[1:, 26] != FLOAT_FILL), "Expected partial-swath nodes reconstructed at t=26"
    assert np.all(nw_out[1:, 26] != FLOAT_FILL) and np.all(dxa_out[1:, 26] != FLOAT_FILL)
    assert np.all(nh_out[:, 25] == FLOAT_FILL), "Expected 0-node pass t=25 gated out on /node/*"
    assert np.all(nh_out[:, 14] == FLOAT_FILL), "Expected whole-pass +12m blunder t=14 gated out on /node/*"
    assert rh_out[25] != FLOAT_FILL and rh_out[14] != FLOAT_FILL, "Expected full open-water /reach/wse feedback"
    assert abs(float(rh_out[14]) - float(np.nanmedian(raw_nh[1:, 14]))) < 1.0, "Whole-pass blunder leaked into reach feedback"
    # 3. Ice timestamps must remain fill
    if ice_reach.any():
        assert np.all(nh_out[:, ice_reach] == FLOAT_FILL)
        assert np.all(nw_out[:, ice_reach] == FLOAT_FILL)
    # 4. +15m node WSE blunder at (2, 11) must be repaired close to raw clean neighborhood
    assert abs(float(nh_out[2, 11]) - float(raw_nh[2, 11])) < 0.8, (nh_out[2, 11], raw_nh[2, 11])
    # 5. Dark-water width collapse (0.35x) on t=10..13 must be largely rescued (> 0.75x of true width)
    ratio_dw = float(np.nanmedian(nw_out[1:, 10:14] / np.maximum(raw_nw[1:, 10:14], 1.0)))
    assert ratio_dw > 0.75, f"Dark-water node width was not rescued: ratio={ratio_dw:.3f}"
    # 6. Strict downhill monotonicity (zero exact-flat plateaus!) across supported nodes at t=26
    prof26 = nh_out[1:, 26]
    assert np.all(np.diff(prof26) < 0.0), f"Expected strictly decreasing nodes, got diffs={np.diff(prof26)}"
    with nc.Dataset(str(out_dir / f"{rid}_prediagnostics.nc"), "r") as pds:
        assert pds.getncattr("node_method") == "wrmc"

    # 7. Verify node_output_policy="observed" leaves unobserved gap t=15 blanked
    in2, out2, entry2, _, _ = make_synthetic_basin(tmp_path / "obs_pol", n_reaches=4, nt=35, with_ice=False, with_blunders=False)
    rid2 = entry2["reach_id"][1]
    p2 = in2 / "swot" / f"{rid2}_SWOT.nc"
    with nc.Dataset(str(p2), "r+") as ds:
        ds.groups["node"].variables["wse"][:, 15] = FLOAT_FILL
        ds.groups["node"].variables["width"][:, 15] = FLOAT_FILL
    process_basin(entry2, in2, out2, JointWRMCModuleConfig(node_method="wrmc", node_output_policy="observed"))
    with nc.Dataset(str(p2), "r") as ds:
        nh2 = np.ma.filled(ds.groups["node"].variables["wse"][:], FLOAT_FILL)
    assert np.all(nh2[:, 15] == FLOAT_FILL), "node_output_policy='observed' should blank gap day"
    assert np.all(nh2[:, 14] != FLOAT_FILL)


def test_real_confluence_basin_cli(tmp_path):
    """Copy one compact basin from a user-supplied Confluence mount."""
    if not os.environ.get("CONFLUENCE_TEST_MNT"):
        pytest.skip("Set CONFLUENCE_TEST_MNT to test a local basin")
    src_mnt = Path(os.environ["CONFLUENCE_TEST_MNT"]).resolve()

    basins = json.loads((src_mnt / "input" / "basin.json").read_text())
    # Pick a compact basin (10-30 reaches) for fast test execution
    chosen = min((b for b in basins if 8 <= len(b["reach_id"]) <= 35), key=lambda b: len(b["reach_id"]))

    in_dir = tmp_path / "input"
    (in_dir / "swot").mkdir(parents=True)
    (in_dir / "sword").mkdir(parents=True)
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)

    # Symlink read-only SWORD; copy SWOT files so we never touch the real run!
    sword_name = chosen["sword"]
    (in_dir / "sword" / sword_name).symlink_to(src_mnt / "input" / "sword" / sword_name)
    for rid in chosen["reach_id"]:
        src_f = src_mnt / "input" / "swot" / f"{rid}_SWOT.nc"
        if src_f.is_file():
            shutil.copy2(src_f, in_dir / "swot" / f"{rid}_SWOT.nc")
    (in_dir / "basin.json").write_text(json.dumps([chosen], indent=2))

    cmd = [
        sys.executable,
        "-m", "joint_wrmc",
        "-j", "basin.json",
        "-i", "0",
        "--input-dir", str(in_dir),
        "--output-dir", str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"CLI failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    # Verify every copied reach produced a valid prediagnostics file and finite non-ice SWOT updates
    pd_files = list(out_dir.glob("*_prediagnostics.nc"))
    assert len(pd_files) == len(list((in_dir / "swot").glob("*_SWOT.nc")))
    assert len(pd_files) >= 6
    with nc.Dataset(str(pd_files[0]), "r") as ds:
        assert "reach" in ds.groups and "node" in ds.groups and "wrmc" in ds.groups
        assert ds.getncattr("module") == "joint_wrmc"
