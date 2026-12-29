"""End-to-end basin processor for the Asymmetric Joint-WRMC Confluence module."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import JointWRMCModuleConfig
from .corridors import (
    SwordReachMeta,
    chunk_long_corridor,
    load_sword_basin_meta,
    partition_basin_into_corridors,
)
from .gaps import GAP_FIELDS, predict_gaps
from .io_nc import (
    ReachSwotData,
    compute_node_updates,
    read_reach_swot_nc,
    update_swot_nc_inplace,
    write_prediagnostics_nc,
)
from .node_wrmc import compute_node_wrmc_with_feedback
from .quality import Quality, corridor_quality
from .slopes import load_sword_node_meta, measured_slopes, node_slopes
from .solver import (
    CorridorArrays,
    compute_consistent_dxa,
    compute_corridor_slopes,
    smooth_monotonic_project_matrix,
    solve_corridor_joint_wrmc,
)


def prefilter_mask(rd: ReachSwotData, cfg: JointWRMCModuleConfig) -> np.ndarray:
    """True where an observation fails one of the enabled hard pre-filters. Missing flags pass."""
    bad = np.zeros(rd.nt, dtype=bool)
    if cfg.prefilter_reach_q_b:
        bad |= (rd.reach_q_b >= 0) & ((rd.reach_q_b & cfg.target_bit_reach) > 0)
    if cfg.prefilter_reach_q_max is not None:
        bad |= (rd.reach_q >= 0) & (rd.reach_q > cfg.prefilter_reach_q_max)
    if cfg.prefilter_xtrk:
        bad |= np.isfinite(rd.xtrk_dist) & (
            (rd.xtrk_dist < cfg.cross_track_dist_min_m) | (rd.xtrk_dist > cfg.cross_track_dist_max_m)
        )
    if cfg.prefilter_dark:
        bad |= np.isfinite(rd.dark_frac) & (rd.dark_frac > cfg.dark_max)
    if cfg.prefilter_obs_frac:
        bad |= np.isfinite(rd.obs_frac_n) & (rd.obs_frac_n <= cfg.obs_frac_min)
    if cfg.prefilter_xovr:
        bad |= (rd.xovr_cal_q >= 0) & (rd.xovr_cal_q > cfg.xover_cal_q_max)
    return bad


def reach_excluded(rd: ReachSwotData, meta: Optional[SwordReachMeta], cfg: JointWRMCModuleConfig) -> bool:
    """Reach-level exclusion (prior width / reach length), using SWORD values with SWOT-file fallback."""
    if cfg.exclude_narrow_reaches:
        pw = meta.p_width if meta is not None else np.nan
        if not np.isfinite(pw):
            fin = rd.p_width[np.isfinite(rd.p_width)]
            pw = float(np.median(fin)) if len(fin) else np.nan
        if np.isfinite(pw) and pw < cfg.prior_reach_width_min_m:
            return True
    if cfg.exclude_short_reaches:
        rl_m = meta.reach_len_km * 1000.0 if meta is not None else np.nan
        if not np.isfinite(rl_m):
            fin = rd.p_length[np.isfinite(rd.p_length)]
            rl_m = float(np.median(fin)) if len(fin) else np.nan
        if np.isfinite(rl_m) and rl_m < cfg.reach_length_min_m:
            return True
    return False


def _masked_copy(rd: ReachSwotData, bad: np.ndarray) -> ReachSwotData:
    """Copy of rd with observation values blanked where bad (flags/metadata untouched)."""
    if not bad.any():
        return rd
    nan_where = lambda a: np.where(bad, np.nan, a)  # noqa: E731
    return dataclasses.replace(
        rd, wse=nan_where(rd.wse), width=nan_where(rd.width), slope=nan_where(rd.slope), slope2=nan_where(rd.slope2)
    )


def _build_corridor_arrays(
    rids: List[int],
    swot_map: Dict[int, ReachSwotData],
    meta_map: Dict[int, SwordReachMeta],
) -> Tuple[CorridorArrays, List[np.ndarray]]:
    """Align all reaches in `rids` onto their union of unique calendar days.

    Returns:
      cor: CorridorArrays of shape (nx, nt_union)
      orig_to_col: list of length nx; each entry is int32 array (nt_orig,) mapping
                   each original reach timestamp to its column index in `cor` (-1 if no valid time).
    """
    nx = len(rids)
    all_days = set()
    for rid in rids:
        td = swot_map[rid].t_days
        for v in td[np.isfinite(td)]:
            all_days.add(int(round(float(v))))
    if not all_days:
        # Degenerate: no valid timestamps at all
        union_days = np.array([0.0], dtype=np.float64)
    else:
        union_days = np.array(sorted(all_days), dtype=np.float64)
    nt = len(union_days)
    day_to_col = {int(round(float(d))): j for j, d in enumerate(union_days)}

    dist_out = np.zeros(nx, dtype=np.float64)
    rch_len = np.full(nx, 10.0, dtype=np.float64)
    p_wse = np.full(nx, np.nan, dtype=np.float64)
    p_width = np.full(nx, 100.0, dtype=np.float64)
    p_slope = np.full(nx, 1e-4, dtype=np.float64)
    obstr = np.zeros(nx, dtype=np.int32)
    lake = np.zeros(nx, dtype=np.int32)
    rtype = np.ones(nx, dtype=np.int32)

    wse = np.full((nx, nt), np.nan, dtype=np.float64)
    wse_u = np.full((nx, nt), np.nan, dtype=np.float64)
    width = np.full((nx, nt), np.nan, dtype=np.float64)
    slope = np.full((nx, nt), np.nan, dtype=np.float64)
    slope2 = np.full((nx, nt), np.nan, dtype=np.float64)
    reach_q = np.full((nx, nt), -1, dtype=np.int32)
    dark_frac = np.full((nx, nt), np.nan, dtype=np.float64)
    xovr_cal_q = np.full((nx, nt), -1, dtype=np.int32)
    ice_clim_f = np.full((nx, nt), -999, dtype=np.int32)
    ice_dyn_f = np.full((nx, nt), -999, dtype=np.int32)
    obs_frac_n = np.full((nx, nt), np.nan, dtype=np.float64)

    orig_to_col: List[np.ndarray] = []

    for i, rid in enumerate(rids):
        rd = swot_map[rid]
        sm = meta_map.get(rid)
        if sm is not None:
            dist_out[i] = sm.dist_out_km
            rch_len[i] = sm.reach_len_km
            p_wse[i] = sm.p_wse
            p_width[i] = sm.p_width
            p_slope[i] = sm.p_slope
            obstr[i] = sm.obstr_type
            lake[i] = sm.lakeflag
            rtype[i] = sm.reach_type
        else:
            dist_out[i] = float((nx - 1 - i) * 10.0)
            pw_fin = rd.p_width[np.isfinite(rd.p_width) & (rd.p_width > 5.0)]
            if len(pw_fin):
                p_width[i] = float(np.median(pw_fin))
            pl_fin = rd.p_length[np.isfinite(rd.p_length) & (rd.p_length > 100.0)]
            if len(pl_fin):
                rch_len[i] = float(np.median(pl_fin)) / 1000.0

        mapping = np.full(rd.nt, -1, dtype=np.int32)
        best_u_for_col: Dict[int, float] = {}
        for t_idx in range(rd.nt):
            td = rd.t_days[t_idx]
            if not np.isfinite(td):
                continue
            j = day_to_col[int(round(float(td)))]
            mapping[t_idx] = j
            # If duplicate same-day pass exists, prefer finite wse with smallest wse_u
            cur_u = float(rd.wse_u[t_idx]) if np.isfinite(rd.wse_u[t_idx]) else 999.0
            if not np.isfinite(rd.wse[t_idx]):
                cur_u += 1e4
            if j not in best_u_for_col or cur_u < best_u_for_col[j]:
                best_u_for_col[j] = cur_u
                wse[i, j] = rd.wse[t_idx]
                wse_u[i, j] = rd.wse_u[t_idx]
                width[i, j] = rd.width[t_idx]
                slope[i, j] = rd.slope[t_idx]
                slope2[i, j] = rd.slope2[t_idx]
                reach_q[i, j] = rd.reach_q[t_idx]
                dark_frac[i, j] = rd.dark_frac[t_idx]
                xovr_cal_q[i, j] = rd.xovr_cal_q[t_idx]
                ice_clim_f[i, j] = rd.ice_clim_f[t_idx]
                ice_dyn_f[i, j] = rd.ice_dyn_f[t_idx]
                obs_frac_n[i, j] = rd.obs_frac_n[t_idx]

        orig_to_col.append(mapping)

    cor = CorridorArrays(
        t_days=union_days,
        dist_out_km=dist_out,
        reach_len_km=rch_len,
        p_wse=p_wse,
        p_width=p_width,
        p_slope=p_slope,
        obstr_type=obstr,
        lakeflag=lake,
        reach_type=rtype,
        wse=wse,
        wse_u=wse_u,
        width=width,
        slope=slope,
        slope2=slope2,
        reach_q=reach_q,
        dark_frac=dark_frac,
        xovr_cal_q=xovr_cal_q,
        ice_clim_f=ice_clim_f,
        ice_dyn_f=ice_dyn_f,
        obs_frac_n=obs_frac_n,
    )
    return cor, orig_to_col


def _solve_full_corridor_with_chunking(
    cor: CorridorArrays,
    cfg: JointWRMCModuleConfig,
) -> Dict[str, np.ndarray]:
    """Run Asymmetric Joint-WRMC on a corridor, smoothly blending overlapping chunks if nx > max_corridor_len."""
    nx, nt = cor.wse.shape
    chunks = chunk_long_corridor(list(range(nx)), max_len=cfg.max_corridor_len, overlap=cfg.corridor_overlap)
    if len(chunks) == 1:
        res = solve_corridor_joint_wrmc(cor, cfg)
        res["slope_pred"] = compute_corridor_slopes(res["wse_pred"], cor, res["slope_supported"], cfg)
        if cfg.gap_diagnostics:
            res["gaps"] = predict_gaps(cor, res["ice_mask"], res["gross_bad_h"])
        res["chunk_Vs"] = [res["V_s"]]
        res["reach_chunk_idx"] = np.zeros(nx, dtype=np.int32)
        return res

    # Blend overlapping chunks smoothly along the reach axis
    acc_keys = ["wse_pred", "wse_std", "wse_pass_bias", "wse_irls_w", "logw_pred", "logw_std", "width_irls_w"]
    accs = {k: np.zeros((nx, nt), dtype=np.float64) for k in acc_keys}
    wt_acc = np.zeros(nx, dtype=np.float64)
    best_bw = np.full(nx, -1.0, dtype=np.float64)
    reach_chunk_idx = np.zeros(nx, dtype=np.int32)
    chunk_Vs: List[np.ndarray] = []
    ice_all = np.zeros((nx, nt), dtype=bool)
    gross_all = np.zeros((nx, nt), dtype=bool)
    supported = np.ones(nx, dtype=bool)
    gap_arrays = {name: np.full((nx, nt), np.nan) for name in GAP_FIELDS} if cfg.gap_diagnostics else {}
    rt_tot = 0.0

    for c_idx, (s0, s1) in enumerate(chunks):
        sub = CorridorArrays(
            t_days=cor.t_days,
            dist_out_km=cor.dist_out_km[s0:s1],
            reach_len_km=cor.reach_len_km[s0:s1],
            p_wse=cor.p_wse[s0:s1],
            p_width=cor.p_width[s0:s1],
            p_slope=cor.p_slope[s0:s1],
            obstr_type=cor.obstr_type[s0:s1],
            lakeflag=cor.lakeflag[s0:s1],
            reach_type=cor.reach_type[s0:s1],
            wse=cor.wse[s0:s1],
            wse_u=cor.wse_u[s0:s1],
            width=cor.width[s0:s1],
            slope=cor.slope[s0:s1],
            slope2=cor.slope2[s0:s1],
            reach_q=cor.reach_q[s0:s1],
            dark_frac=cor.dark_frac[s0:s1],
            xovr_cal_q=cor.xovr_cal_q[s0:s1],
            ice_clim_f=cor.ice_clim_f[s0:s1],
            ice_dyn_f=cor.ice_dyn_f[s0:s1],
            obs_frac_n=cor.obs_frac_n[s0:s1],
        )
        res_c = solve_corridor_joint_wrmc(sub, cfg)
        rt_tot += float(res_c["runtime_s"])
        seg_n = s1 - s0
        bw = np.ones(seg_n, dtype=np.float64)
        ov = min(cfg.corridor_overlap, cfg.max_corridor_len // 3)
        if c_idx > 0 and ov > 1:
            n_ramp = min(ov, seg_n)
            bw[:n_ramp] = np.linspace(0.1, 1.0, n_ramp)
        if c_idx < len(chunks) - 1 and ov > 1:
            n_ramp = min(ov, seg_n)
            bw[-n_ramp:] = np.minimum(bw[-n_ramp:], np.linspace(1.0, 0.1, n_ramp))

        chunk_Vs.append(res_c["V_s"])
        for k in acc_keys:
            accs[k][s0:s1] += res_c[k] * bw[:, None]
        wt_acc[s0:s1] += bw
        better = bw > best_bw[s0:s1]
        if cfg.gap_diagnostics:
            # Keep a point and its calibrated bounds together from one chunk.
            gaps = predict_gaps(sub, res_c["ice_mask"], res_c["gross_bad_h"])
            for name, values in gaps.items():
                gap_arrays[name][s0:s1][better] = values[better]
        best_bw[s0:s1] = np.where(better, bw, best_bw[s0:s1])
        reach_chunk_idx[s0:s1] = np.where(better, c_idx, reach_chunk_idx[s0:s1])
        ice_all[s0:s1] |= res_c["ice_mask"]
        gross_all[s0:s1] |= res_c["gross_bad_h"]
        supported[s0:s1] &= res_c["slope_supported"]  # a blend with an unsupported profile is unsupported

    out = {k: accs[k] / wt_acc[:, None] for k in acc_keys}
    out["width_pred"] = np.exp(np.clip(out["logw_pred"], np.log(5.0), np.log(1e5)))
    out["ice_mask"] = ice_all
    out["gross_bad_h"] = gross_all
    out["slope_supported"] = supported
    out["slope_pred"] = compute_corridor_slopes(out["wse_pred"], cor, supported, cfg)
    out["chunk_Vs"] = chunk_Vs
    out["reach_chunk_idx"] = reach_chunk_idx
    if cfg.gap_diagnostics:
        out["gaps"] = gap_arrays
    out["runtime_s"] = rt_tot
    return out


def process_basin(
    basin_entry: Dict,
    input_dir: str | Path,
    output_dir: str | Path,
    cfg: JointWRMCModuleConfig,
    dry_run: bool = False,
    collect: Optional[Dict[int, Dict[str, np.ndarray]]] = None,
    collect_nodes: bool = False,
) -> Dict[str, int | float | str]:
    """Process one entry of input/basin.json: partition -> Joint-WRMC -> update SWOT.nc + diagnostics.

    If `collect` is given, per-reach outputs (on each reach's original timestamps) are stored in it,
    keyed by reach id; combine with dry_run=True to evaluate configurations without writing files.
    """
    t0 = time.perf_counter()
    in_dir = Path(input_dir)
    out_dir = Path(output_dir)
    basin_id = str(basin_entry.get("basin_id", "unknown"))
    reach_ids = [int(r) for r in basin_entry.get("reach_id", [])]
    sword_path = in_dir / "sword" / basin_entry["sword"]
    swot_dir = in_dir / "swot"

    # Load all existing non-empty SWOT reach files for this basin (raw: used for writing back)
    swot_map: Dict[int, ReachSwotData] = {}
    missing_swot = 0
    for rid in reach_ids:
        rd = read_reach_swot_nc(swot_dir / f"{rid}_SWOT.nc", rid)
        if rd is not None:
            swot_map[rid] = rd
        else:
            missing_swot += 1

    if not swot_map:
        return {
            "basin_id": basin_id,
            "n_requested": len(reach_ids),
            "n_processed": 0,
            "n_missing_swot": missing_swot,
            "n_excluded": 0,
            "n_corridors": 0,
            "runtime_s": float(time.perf_counter() - t0),
        }

    meta_map = load_sword_basin_meta(sword_path, list(swot_map.keys()))

    # Reach-level exclusions, then observation-level pre-filters on the copies used for fitting
    excluded = [rid for rid, rd in swot_map.items() if reach_excluded(rd, meta_map.get(rid), cfg)]
    fit_map: Dict[int, ReachSwotData] = {
        rid: _masked_copy(rd, prefilter_mask(rd, cfg)) for rid, rd in swot_map.items() if rid not in excluded
    }
    corridors = partition_basin_into_corridors(meta_map, list(fit_map.keys())) if fit_map else []
    need_node_meta = (cfg.slope_source == "node") or (cfg.node_method == "wrmc")
    node_meta = load_sword_node_meta(sword_path, list(fit_map.keys())) if (need_node_meta and fit_map) else {}

    def _ice_mask(rd: ReachSwotData) -> np.ndarray:
        return ((rd.ice_clim_f >= 0) & (rd.ice_clim_f > cfg.ice_clim_max)) | (
            (rd.ice_dyn_f >= 0) & (rd.ice_dyn_f < 10) & (rd.ice_dyn_f > cfg.ice_dyn_max)
        )

    def _emit(rd, wse_new, wse_std, wse_pb, wse_iw, width_new, logw_std, width_iw, slope_new,
              ice_orig, gross_orig, c_idx, c_size, slope1_new=None,
              node_updates=None, node_flags=None, quality=Quality(), gaps=None) -> None:
        # slope_new -> reach slope2 (and node slopes); slope1_new -> reach slope (defaults to slope_new)
        if slope1_new is None:
            slope1_new = slope_new
        # Consistent trapezoidal d_x_area on valid open-water timestamps
        valid_open = np.isfinite(wse_new) & np.isfinite(width_new) & (~ice_orig if cfg.mask_ice_as_fill else True)
        dxa_new = compute_consistent_dxa(wse_new, width_new, rd.d_x_area, valid_open)

        if node_updates is None or node_flags is None:
            node_updates, node_flags = compute_node_updates(
                rd, wse_new, width_new, slope_new, ice_orig, cfg, wse_pass_bias=wse_pb
            )

        if collect is not None:
            entry_c: Dict[str, np.ndarray] = {
                "time_sec": rd.time_sec, "wse": wse_new, "width": width_new, "slope": slope_new, "slope1": slope1_new,
                "d_x_area": dxa_new, "wse_std": wse_std, "wse_irls_w": wse_iw, "ice": ice_orig, "gross": gross_orig,
                "corridor_size": np.int32(c_size),
            }
            entry_c.update(dataclasses.asdict(quality))
            if gaps is not None:
                entry_c.update({f"gap_{key}": arr for key, arr in gaps.items()})
            if collect_nodes and node_updates:
                entry_c["node_wse"] = node_updates["wse"]
                entry_c["node_width"] = node_updates["width"]
                entry_c["node_d_x_area"] = node_updates["d_x_area"]
            collect[rd.reach_id] = entry_c
        if dry_run:
            return
        update_swot_nc_inplace(rd, wse_new, width_new, slope1_new, slope_new, dxa_new, node_updates, cfg)
        write_prediagnostics_nc(
            out_dir, rd, wse_new, wse_std, wse_pb, wse_iw,
            width_new, logw_std, width_iw, slope_new, dxa_new,
            ice_orig, gross_orig, node_flags,
            basin_id=basin_id, corridor_idx=c_idx, corridor_size=c_size, cfg=cfg,
            quality=quality, gaps=gaps,
        )

    n_processed = 0
    n_insufficient = 0
    n_node_slope = 0
    n_node_feedback = 0
    for c_idx, cor_rids in enumerate(corridors):
        cor, orig_to_col = _build_corridor_arrays(cor_rids, fit_map, meta_map)
        res = _solve_full_corridor_with_chunking(cor, cfg)

        # Stage 1 -> per-reach arrays (and Stage 2 node WRMC when node_method == 'wrmc')
        staged = []
        run_node_wrmc = cfg.node_method == "wrmc"
        for i, rid in enumerate(cor_rids):
            rd = swot_map[rid]
            rd_fit = fit_map[rid]
            col_map = orig_to_col[i]
            has_col = col_map >= 0

            ice_orig = _ice_mask(rd)
            gross_orig = np.zeros(rd.nt, dtype=bool)

            wse_new = np.full(rd.nt, np.nan, dtype=np.float64)
            wse_std = np.full(rd.nt, np.nan, dtype=np.float64)
            wse_pb = np.full(rd.nt, np.nan, dtype=np.float64)
            wse_iw = np.zeros(rd.nt, dtype=np.float64)
            width_new = np.full(rd.nt, np.nan, dtype=np.float64)
            logw_std = np.full(rd.nt, np.nan, dtype=np.float64)
            width_iw = np.zeros(rd.nt, dtype=np.float64)
            slope_new = np.full(rd.nt, np.nan, dtype=np.float64)

            V_s_cor = res["chunk_Vs"][int(res["reach_chunk_idx"][i])]
            V_s_reach = np.zeros((rd.nt, V_s_cor.shape[1]), dtype=np.float64)
            if has_col.any():
                jj = col_map[has_col]
                wse_new[has_col] = res["wse_pred"][i, jj]
                wse_std[has_col] = res["wse_std"][i, jj]
                wse_pb[has_col] = res["wse_pass_bias"][i, jj]
                wse_iw[has_col] = res["wse_irls_w"][i, jj]
                width_new[has_col] = res["width_pred"][i, jj]
                logw_std[has_col] = res["logw_std"][i, jj]
                width_iw[has_col] = res["width_irls_w"][i, jj]
                slope_new[has_col] = res["slope_pred"][i, jj]
                gross_orig[has_col] = res["gross_bad_h"][i, jj]
                V_s_reach[has_col] = V_s_cor[jj]

            # Alternative slope sources (corridor slope is kept as the fallback for "node")
            slope1_new = slope_new.copy()
            if cfg.slope_source != "corridor":
                sm = meta_map.get(rid)
                p_slp = sm.p_slope if sm is not None else 1e-4
                if cfg.slope_source == "measured":
                    slope1_new, slope_new = measured_slopes(rd_fit, ice_orig | gross_orig, p_slp, cfg)
                else:
                    ns = node_slopes(rd, node_meta.get(rid), ice_orig | gross_orig | prefilter_mask(rd, cfg),
                                     p_slp, sm.lakeflag if sm is not None else 0, cfg)
                    if ns is not None:
                        slope_new, slope1_new = ns, ns.copy()
                        n_node_slope += 1

            # Mask ice-covered timestamps as fill (never estimate during ice!)
            if cfg.mask_ice_as_fill and ice_orig.any():
                wse_new[ice_orig] = np.nan
                width_new[ice_orig] = np.nan
                slope_new[ice_orig] = np.nan
                slope1_new[ice_orig] = np.nan

            # Reaches with too little usable data are written as fill rather than fabricated
            usable = np.isfinite(rd_fit.wse) & ~ice_orig & ~gross_orig
            if int(usable.sum()) < cfg.min_usable_obs:
                wse_new[:] = np.nan
                width_new[:] = np.nan
                slope_new[:] = np.nan
                slope1_new[:] = np.nan
                n_insufficient += 1

            # Restrict written timestamps per output_policy
            if cfg.output_policy == "observed":
                keep_h = keep_w = np.isfinite(rd.wse) | np.isfinite(rd.width)
            elif cfg.output_policy == "valid":
                keep_h = np.isfinite(rd_fit.wse) & ~gross_orig
                keep_w = np.isfinite(rd_fit.width)
            else:
                keep_h = keep_w = np.ones(rd.nt, dtype=bool)
            wse_new[~keep_h] = np.nan
            slope_new[~keep_h] = np.nan
            slope1_new[~keep_h] = np.nan
            width_new[~keep_w] = np.nan

            sm = meta_map.get(rid)
            node_updates, node_flags, reach_fb = None, None, None
            if run_node_wrmc:
                node_updates, node_flags, reach_fb = compute_node_wrmc_with_feedback(
                    rd, wse_new, width_new, slope_new, ice_orig, cfg,
                    wse_pass_bias=wse_pb, V_s_reach=V_s_reach,
                    node_meta=node_meta.get(rid), lakeflag=sm.lakeflag if sm is not None else 0,
                )

            staged.append({
                "i": i, "rd": rd, "col_map": col_map, "has_col": has_col,
                "wse_new": wse_new, "wse_std": wse_std, "wse_pb": wse_pb, "wse_iw": wse_iw,
                "width_new": width_new, "logw_std": logw_std, "width_iw": width_iw,
                "slope_new": slope_new, "slope1_new": slope1_new,
                "ice_orig": ice_orig, "gross_orig": gross_orig,
                "node_updates": node_updates, "node_flags": node_flags, "reach_fb": reach_fb,
            })

        # Stage-3 Node -> Reach Feedback: update corridor WSE/width/slopes from clean Stage-2 nodes
        if run_node_wrmc and cfg.node_feedback_to_reach and any(st["reach_fb"] is not None for st in staged):
            wse_cor_fb = res["wse_pred"].copy()
            fb_flags = [False] * len(staged)
            for st in staged:
                fb = st["reach_fb"]
                if fb is None:
                    continue
                i = st["i"]
                ok_fb = st["has_col"] & np.isfinite(st["wse_new"]) & np.isfinite(fb["wse"])
                if ok_fb.any():
                    jj_fb = st["col_map"][ok_fb]
                    wse_cor_fb[i, jj_fb] = fb["wse"][ok_fb]
                    fb_flags[i] = True
                    n_node_feedback += 1
                ok_w = np.isfinite(st["width_new"]) & np.isfinite(fb["width"])
                if ok_w.any():
                    st["width_new"][ok_w] = fb["width"][ok_w]

            if cfg.apply_monotonic_wse and len(cor_rids) >= 2:
                wse_cor_fb = smooth_monotonic_project_matrix(
                    wse_cor_fb, cor.dist_out_km, obstr_type=cor.obstr_type, lam_curv=cfg.lam_curv_mono,
                    baseline_profile=np.median(wse_cor_fb, axis=1), lakeflag=cor.lakeflag,
                    reach_type=cor.reach_type, guard_breaks=cfg.guard_monotonic, n_iter=25,
                )
            slope_cor_fb = compute_corridor_slopes(wse_cor_fb, cor, res["slope_supported"], cfg)

            for st in staged:
                i = st["i"]
                ok_h = st["has_col"] & np.isfinite(st["wse_new"])
                if ok_h.any():
                    jj = st["col_map"][ok_h]
                    if fb_flags[i] or (cfg.apply_monotonic_wse and len(cor_rids) >= 2):
                        st["wse_new"][ok_h] = wse_cor_fb[i, jj]
                    if cfg.slope_source == "corridor":
                        ok_s = st["has_col"] & np.isfinite(st["slope_new"])
                        st["slope_new"][ok_s] = slope_cor_fb[i, st["col_map"][ok_s]]
                        st["slope1_new"][ok_s] = st["slope_new"][ok_s]
                        nu = st["node_updates"]
                        if nu and "wse" in nu:
                            nslp = np.where(
                                np.isfinite(nu["wse"]) & np.isfinite(st["slope_new"])[None, :],
                                st["slope_new"][None, :], np.nan,
                            )
                            nu["slope"] = nslp
                            nu["slope2"] = nslp.copy()

        for st, quality in zip(staged, corridor_quality(staged)):
            gaps = None
            if cfg.gap_diagnostics:
                keep = st["has_col"] & ~st["ice_orig"]
                gaps = {}
                for name, values in res["gaps"].items():
                    arr = np.full(st["rd"].nt, np.nan)
                    arr[keep] = values[st["i"], st["col_map"][keep]]
                    gaps[name] = arr
            _emit(st["rd"], st["wse_new"], st["wse_std"], st["wse_pb"], st["wse_iw"],
                  st["width_new"], st["logw_std"], st["width_iw"], st["slope_new"],
                  st["ice_orig"], st["gross_orig"], c_idx, len(cor_rids),
                  slope1_new=st["slope1_new"], node_updates=st["node_updates"], node_flags=st["node_flags"],
                  quality=quality, gaps=gaps)
            n_processed += 1

    # Excluded reaches are written as fill throughout (as prediagnostics does)
    for rid in excluded:
        rd = swot_map[rid]
        nan_t = np.full(rd.nt, np.nan, dtype=np.float64)
        zero_t = np.zeros(rd.nt, dtype=np.float64)
        _emit(rd, nan_t, nan_t, nan_t, zero_t, nan_t, nan_t, zero_t, nan_t,
              _ice_mask(rd), np.zeros(rd.nt, dtype=bool), -1, 0)
        n_processed += 1

    return {
        "basin_id": basin_id,
        "n_requested": len(reach_ids),
        "n_processed": n_processed,
        "n_missing_swot": missing_swot,
        "n_excluded": len(excluded),
        "n_insufficient": n_insufficient,
        "n_node_slope": n_node_slope,
        "n_node_feedback": n_node_feedback,
        "n_corridors": len(corridors),
        "runtime_s": float(time.perf_counter() - t0),
    }


def load_basin_entries(basin_json_path: str | Path) -> List[Dict]:
    with open(basin_json_path) as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected nonempty JSON list in {basin_json_path}")
    for i, entry in enumerate(data):
        if not isinstance(entry, dict) or not isinstance(entry.get("reach_id"), list) or not entry.get("sword"):
            raise ValueError(f"Entry {i} must supply a reach_id list and sword filename")
    return data
