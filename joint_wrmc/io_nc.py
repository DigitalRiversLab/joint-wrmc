"""Confluence NetCDF4 I/O: read <rid>_SWOT.nc, update in place, and write backward-compatible
<rid>_prediagnostics.nc + rich /wrmc diagnostic variables.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import netCDF4 as nc
import numpy as np

from . import __version__
from .config import JointWRMCModuleConfig
from .gaps import GAP_FIELDS
from .quality import Quality
from .solver import compute_consistent_dxa

FLOAT_FILL = -999999999999.0
INT_FILL = -999


def _clean_float(arr: np.ndarray, lo: float = -1e8, hi: float = 1e8) -> np.ndarray:
    a = np.asarray(np.ma.filled(arr, np.nan), dtype=np.float64)
    a = np.where(np.isfinite(a) & (a > lo) & (a < hi), a, np.nan)
    return a


def _clean_int(arr: np.ndarray, default: int = -999) -> np.ndarray:
    a = np.asarray(np.ma.filled(arr, default), dtype=np.int32)
    return a


@dataclass
class ReachSwotData:
    reach_id: int
    swot_path: Path
    nt: int
    nx_nodes: int
    time_sec: np.ndarray       # (nt,) seconds since 2000-01-01
    t_days: np.ndarray         # (nt,) float64 days since 2023-07-01 (rounded day for corridor alignment)
    time_str_raw: np.ndarray   # (nt, chartime) |S1
    wse: np.ndarray            # (nt,)
    wse_u: np.ndarray          # (nt,)
    width: np.ndarray          # (nt,)
    p_width: np.ndarray        # (nt,)
    p_length: np.ndarray       # (nt,)
    slope: np.ndarray          # (nt,)
    slope2: np.ndarray         # (nt,)
    d_x_area: np.ndarray       # (nt,)
    reach_q: np.ndarray        # (nt,)
    reach_q_b: np.ndarray      # (nt,)
    dark_frac: np.ndarray      # (nt,)
    ice_clim_f: np.ndarray     # (nt,)
    ice_dyn_f: np.ndarray      # (nt,)
    obs_frac_n: np.ndarray     # (nt,)
    xovr_cal_q: np.ndarray     # (nt,)
    xtrk_dist: np.ndarray      # (nt,)
    # Node arrays (nx_nodes, nt)
    node_id: Optional[np.ndarray] = None       # (nx_nodes,) int64
    node_wse: Optional[np.ndarray] = None
    node_wse_u: Optional[np.ndarray] = None
    node_q: Optional[np.ndarray] = None
    node_width: Optional[np.ndarray] = None
    node_slope: Optional[np.ndarray] = None
    node_slope2: Optional[np.ndarray] = None
    node_dxa: Optional[np.ndarray] = None
    node_q_b: Optional[np.ndarray] = None
    node_dark_frac: Optional[np.ndarray] = None
    node_ice_clim_f: Optional[np.ndarray] = None
    node_ice_dyn_f: Optional[np.ndarray] = None
    node_xovr_cal_q: Optional[np.ndarray] = None
    node_xtrk_dist: Optional[np.ndarray] = None
    node_p_width: Optional[np.ndarray] = None
    node_n_good_pix: Optional[np.ndarray] = None


# Seconds between 2000-01-01T00:00:00Z and 2023-07-01T00:00:00Z
_SEC_2000_TO_2023_07_01 = 741484800.0


def read_reach_swot_nc(swot_path: str | Path, reach_id: int) -> Optional[ReachSwotData]:
    """Read a Confluence <rid>_SWOT.nc file. Returns None if file missing or nt == 0."""
    p = Path(swot_path)
    if not p.is_file() or p.stat().st_size == 0:
        return None
    with nc.Dataset(str(p), "r") as ds:
        if "reach" not in ds.groups or "nt" not in ds.dimensions:
            return None
        nt = int(len(ds.dimensions["nt"]))
        if nt == 0:
            return None
        nx_nodes = int(len(ds.dimensions["nx"])) if "nx" in ds.dimensions else 0
        rg = ds.groups["reach"]

        def _rf(name: str, lo: float = -1e8, hi: float = 1e8) -> np.ndarray:
            if name not in rg.variables:
                return np.full(nt, np.nan, dtype=np.float64)
            return _clean_float(rg.variables[name][:], lo=lo, hi=hi)

        def _ri(name: str) -> np.ndarray:
            if name not in rg.variables:
                return np.full(nt, INT_FILL, dtype=np.int32)
            return _clean_int(rg.variables[name][:])

        t_sec = _rf("time", lo=0.0, hi=1e11)
        t_days = np.where(np.isfinite(t_sec), np.floor((t_sec - _SEC_2000_TO_2023_07_01) / 86400.0), np.nan)
        t_str_raw = np.asarray(rg.variables["time_str"][:]) if "time_str" in rg.variables else np.zeros((nt, 20), dtype="|S1")

        # Node group
        node_kw: Dict[str, Optional[np.ndarray]] = {}
        if "node" in ds.groups and nx_nodes > 0:
            ng = ds.groups["node"]

            def _nf(name: str, lo: float = -1e8, hi: float = 1e8) -> np.ndarray:
                if name not in ng.variables:
                    return np.full((nx_nodes, nt), np.nan, dtype=np.float64)
                return _clean_float(ng.variables[name][:], lo=lo, hi=hi)

            def _ni(name: str) -> np.ndarray:
                if name not in ng.variables:
                    return np.full((nx_nodes, nt), INT_FILL, dtype=np.int32)
                return _clean_int(ng.variables[name][:])

            node_kw = dict(
                node_id=(np.asarray(np.ma.filled(ng.variables["node_id"][:], -1), dtype=np.int64).reshape(-1)
                         if "node_id" in ng.variables else None),
                node_wse=_nf("wse", lo=-1000.0, hi=9000.0),
                node_wse_u=_nf("wse_u", lo=0.0, hi=1e4),
                node_q=_ni("node_q"),
                node_width=_nf("width", lo=0.0, hi=1e6),
                node_slope=_nf("slope", lo=-1.0, hi=1.0),
                node_slope2=_nf("slope2", lo=-1.0, hi=1.0),
                node_dxa=_nf("d_x_area", lo=-1e9, hi=1e9),
                node_q_b=_ni("node_q_b"),
                node_dark_frac=_nf("dark_frac", lo=0.0, hi=1.0),
                node_ice_clim_f=_ni("ice_clim_f"),
                node_ice_dyn_f=_ni("ice_dyn_f"),
                node_xovr_cal_q=_ni("xovr_cal_q"),
                node_xtrk_dist=np.abs(_nf("xtrk_dist", lo=-1e6, hi=1e6)),
                node_p_width=_nf("p_width", lo=0.0, hi=1e6),
                node_n_good_pix=_ni("n_good_pix"),
            )

        return ReachSwotData(
            reach_id=int(reach_id),
            swot_path=p,
            nt=nt,
            nx_nodes=nx_nodes,
            time_sec=t_sec,
            t_days=t_days,
            time_str_raw=t_str_raw,
            wse=_rf("wse", lo=-1000.0, hi=9000.0),
            wse_u=_rf("wse_u", lo=0.0, hi=1e4),
            width=_rf("width", lo=0.0, hi=1e6),
            p_width=_rf("p_width", lo=0.0, hi=1e6),
            p_length=_rf("p_length", lo=0.0, hi=1e7),
            slope=_rf("slope", lo=-1.0, hi=1.0),
            slope2=_rf("slope2", lo=-1.0, hi=1.0),
            d_x_area=_rf("d_x_area", lo=-1e9, hi=1e9),
            reach_q=_ri("reach_q"),
            reach_q_b=_ri("reach_q_b"),
            dark_frac=_rf("dark_frac", lo=0.0, hi=1.0),
            ice_clim_f=_ri("ice_clim_f"),
            ice_dyn_f=_ri("ice_dyn_f"),
            obs_frac_n=_rf("obs_frac_n", lo=0.0, hi=1.0),
            xovr_cal_q=_ri("xovr_cal_q"),
            xtrk_dist=np.abs(_rf("xtrk_dist", lo=-1e6, hi=1e6)),
            **node_kw,
        )


def compute_node_updates(
    rdata: ReachSwotData,
    wse_reach_new: np.ndarray,
    width_reach_new: np.ndarray,
    slope_reach_new: np.ndarray,
    ice_reach_mask: np.ndarray,
    cfg: JointWRMCModuleConfig,
    wse_pass_bias: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Apply corridor pass-bias correction, node QC, outlier screening, slope broadcast, and
    consistent d_x_area to /node/*.

    Note: raw valid nodes are NOT shifted by ``wse_reach_new - rdata.wse`` or scaled by
    ``width_reach_new / rdata.width`` because partial-swath / bad-node reach errors can differ
    by several meters or factors of 2-4x from clean nodes on the same pass, corrupting node-based
    FLPEs (especially SIC4DVAR's ``z_bed`` / ``min_t(node/wse)``). Only the corridor-estimated
    ``wse_pass_bias`` is subtracted from valid node WSE.
    """
    nx, nt = rdata.nx_nodes, rdata.nt
    if nx == 0 or rdata.node_wse is None:
        return {}, {}

    # Standard prediagnostics node flags (0=not_overwritten, 1=overwritten/flagged)
    n_ice = ((rdata.node_ice_clim_f >= 0) & (rdata.node_ice_clim_f > cfg.ice_clim_max)) | (
        (rdata.node_ice_dyn_f >= 0) & (rdata.node_ice_dyn_f < 10) & (rdata.node_ice_dyn_f > cfg.ice_dyn_max)
    )
    if cfg.mask_ice_as_fill:
        n_ice = n_ice | ice_reach_mask[None, :]
    n_dark = np.isfinite(rdata.node_dark_frac) & (rdata.node_dark_frac > cfg.dark_max)
    n_xtrk = np.isfinite(rdata.node_xtrk_dist) & (
        (rdata.node_xtrk_dist < cfg.cross_track_dist_min_m) | (rdata.node_xtrk_dist > cfg.cross_track_dist_max_m)
    )
    n_bit = (rdata.node_q_b >= 0) & ((rdata.node_q_b & cfg.target_bit_node) > 0)
    n_xovr = (rdata.node_xovr_cal_q >= 0) & (rdata.node_xovr_cal_q > cfg.xover_cal_q_max)
    n_pw = np.isfinite(rdata.node_p_width) & (rdata.node_p_width < cfg.prior_node_width_min_m)
    n_pix = (rdata.node_n_good_pix >= 0) & (rdata.node_n_good_pix < cfg.n_node_pix_min)

    n_bad = (n_dark | n_xtrk | n_bit | n_xovr | n_pw | n_pix) if cfg.node_apply_quality_flags else np.zeros((nx, nt), bool)

    # Subtract only the corridor-estimated pass bias (clamped safely) from valid non-ice nodes
    if wse_pass_bias is not None:
        pb = np.where(np.isfinite(wse_pass_bias), np.clip(wse_pass_bias, -1.0, 1.0), 0.0)
    else:
        pb = np.zeros(nt, dtype=np.float64)

    reach_ok_h = (~ice_reach_mask) & np.isfinite(wse_reach_new)
    node_valid_h = np.isfinite(rdata.node_wse) & (~n_ice) & (~n_bad) & reach_ok_h[None, :]
    node_wse_new = np.where(node_valid_h, rdata.node_wse - pb[None, :], np.nan)

    # Node WSE outlier screening:
    # 1) Intra-reach outliers: node deviating > node_outlier_m from the day's static node profile
    #    (using unbiased per-node static offset delta_k = median_t(node_wse - wse_reach_new)).
    # 2) Whole-pass node blunders (e.g. phase-unwrapping jumps affecting all nodes on a pass):
    #    days where the day-median node stage is outside Tukey 1.5*IQR AND disagrees with
    #    wse_reach_new (so real flood peaks tracked by WRMC survive), or outside extreme
    #    3.5*IQR low / 5.0*IQR high fences.
    n_out = np.zeros((nx, nt), bool)
    if cfg.node_outlier_m > 0:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            delta_k = np.nanmedian(np.where(np.isfinite(node_wse_new), node_wse_new - wse_reach_new[None, :], np.nan), axis=1, keepdims=True)
            nh_ref = node_wse_new - delta_k
            day_h = np.nanmedian(nh_ref, axis=0, keepdims=True)
            n_out = np.isfinite(nh_ref) & np.isfinite(day_h) & (np.abs(nh_ref - day_h) > cfg.node_outlier_m)
            dh_fin = day_h[0, np.isfinite(day_h[0])]
            if len(dh_fin) >= 6:
                q25, q75 = np.quantile(dh_fin, [0.25, 0.75])
                iqr = max(float(q75 - q25), 0.3)
                d_thresh = max(1.0, 0.5 * cfg.node_outlier_m)
                out_tuk = np.isfinite(day_h[0]) & ((day_h[0] < q25 - 1.5 * iqr) | (day_h[0] > q75 + 1.5 * iqr))
                far_wrmc = np.isfinite(day_h[0]) & np.isfinite(wse_reach_new) & (np.abs(day_h[0] - wse_reach_new) > d_thresh)
                extreme = np.isfinite(day_h[0]) & ((day_h[0] < q25 - 3.5 * iqr) | (day_h[0] > q75 + 5.0 * iqr))
                bad_day = (out_tuk & far_wrmc) | extreme
                n_out |= bad_day[None, :] & np.isfinite(node_wse_new)
        node_wse_new[n_out] = np.nan

    # Clean QC-passing node widths (never rescaled by noisy width_reach_new / rdata.width);
    # blank days where reach width is fill or where all node WSE was screened as a blunder.
    node_valid_w = (
        np.isfinite(rdata.node_width)
        & (rdata.node_width > 1.0)
        & (~n_ice)
        & (~n_bad)
        & np.isfinite(width_reach_new)[None, :]
    )
    node_width_new = np.where(node_valid_w, np.clip(rdata.node_width, 5.0, 1e5), np.nan)
    # Blank node widths on timestamps where all valid node WSE was dropped as an outlier/blunder
    all_h_screened = np.any(node_valid_h, axis=0) & (~np.any(np.isfinite(node_wse_new), axis=0))
    node_width_new[:, all_h_screened] = np.nan

    # Broadcast denoised reach slope onto valid non-ice nodes
    node_slope_new = np.where(np.isfinite(node_wse_new) & np.isfinite(slope_reach_new)[None, :], slope_reach_new[None, :], np.nan)
    node_slope2_new = node_slope_new.copy()

    # Consistent per-node trapezoidal d_x_area
    node_dxa_new = np.full((nx, nt), np.nan, dtype=np.float64)
    for k in range(nx):
        node_dxa_new[k] = compute_consistent_dxa(
            node_wse_new[k], node_width_new[k], rdata.node_dxa[k], (~n_ice[k]) & np.isfinite(node_wse_new[k]) & np.isfinite(node_width_new[k])
        )

    updates = {
        "wse": node_wse_new,
        "width": node_width_new,
        "slope": node_slope_new,
        "slope2": node_slope2_new,
        "d_x_area": node_dxa_new,
    }
    flags = {
        "ice_clim_f": n_ice.astype(np.int32),
        "dark_frac": n_dark.astype(np.int32),
        "x_trk_dist_flag": n_xtrk.astype(np.int32),
        "node_q_b": n_bit.astype(np.int32),
        "xovr_cal_q": n_xovr.astype(np.int32),
        "prior_width_flag": n_pw.astype(np.int32),
        "width_outliers": np.zeros((nx, nt), dtype=np.int32),
        "wse_outliers": n_out.astype(np.int32),
        "slope_outliers": np.zeros((nx, nt), dtype=np.int32),
        "slope2_outliers": np.zeros((nx, nt), dtype=np.int32),
        "low_slope_flag": np.zeros((nx, nt), dtype=np.int32),
        "d_x_area_flag": (~np.isfinite(node_dxa_new)).astype(np.int32),
        "good_pix_flag": n_pix.astype(np.int32),
    }
    return updates, flags


def _to_nc_float(arr: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), arr, FLOAT_FILL).astype(np.float64)


def update_swot_nc_inplace(
    rdata: ReachSwotData,
    wse_new: np.ndarray,
    width_new: np.ndarray,
    slope_new: np.ndarray,
    slope2_new: np.ndarray,
    dxa_new: np.ndarray,
    node_updates: Dict[str, np.ndarray],
    cfg: JointWRMCModuleConfig,
) -> None:
    """Overwrite denoised/consistent variables in place in <rid>_SWOT.nc."""
    with nc.Dataset(str(rdata.swot_path), "r+") as ds:
        rg = ds.groups["reach"]
        if cfg.update_wse and "wse" in rg.variables:
            rg.variables["wse"][:] = _to_nc_float(wse_new)
        if cfg.update_width and "width" in rg.variables:
            rg.variables["width"][:] = _to_nc_float(width_new)
        if cfg.update_slope and "slope" in rg.variables:
            rg.variables["slope"][:] = _to_nc_float(slope_new)
        if cfg.update_slope2 and "slope2" in rg.variables:
            rg.variables["slope2"][:] = _to_nc_float(slope2_new)
        if cfg.update_dxa and "d_x_area" in rg.variables:
            rg.variables["d_x_area"][:] = _to_nc_float(dxa_new)

        if cfg.update_nodes and node_updates and "node" in ds.groups:
            ng = ds.groups["node"]
            for vname, arr in node_updates.items():
                if vname in ng.variables and arr.shape == ng.variables[vname].shape:
                    ng.variables[vname][:] = _to_nc_float(arr)


def write_prediagnostics_nc(
    output_dir: str | Path,
    rdata: ReachSwotData,
    wse_new: np.ndarray,
    wse_std: np.ndarray,
    wse_pass_bias: np.ndarray,
    wse_irls_w: np.ndarray,
    width_new: np.ndarray,
    logw_std: np.ndarray,
    width_irls_w: np.ndarray,
    slope_new: np.ndarray,
    dxa_new: np.ndarray,
    ice_mask: np.ndarray,
    gross_bad_h: np.ndarray,
    node_flags: Dict[str, np.ndarray],
    basin_id: str,
    corridor_idx: int,
    corridor_size: int,
    cfg: JointWRMCModuleConfig,
    quality: Quality = Quality(),
    gaps: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write <rid>_prediagnostics.nc with backward-compatible /reach + /node groups plus /wrmc."""
    out_path = Path(output_dir) / f"{rdata.reach_id}_prediagnostics.nc"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Decode time_str to strings for coordinate var
    time_strs = []
    for t in range(rdata.nt):
        row = rdata.time_str_raw[t]
        try:
            s = b"".join(row).decode("ascii", errors="ignore").strip("\x00 ")
        except Exception:
            s = ""
        time_strs.append(s or "no_data")

    # Standard reach-level compatibility flags (1 = flagged/repaired/masked, 0 = clean)
    r_ice = ice_mask.astype(np.int32)
    r_dark = (np.isfinite(rdata.dark_frac) & (rdata.dark_frac > cfg.dark_max)).astype(np.int32)
    r_xtrk = (np.isfinite(rdata.xtrk_dist) & ((rdata.xtrk_dist < cfg.cross_track_dist_min_m) | (rdata.xtrk_dist > cfg.cross_track_dist_max_m))).astype(np.int32)
    r_bit = ((rdata.reach_q_b >= 0) & ((rdata.reach_q_b & cfg.target_bit_reach) > 0)).astype(np.int32)
    r_xovr = ((rdata.xovr_cal_q >= 0) & (rdata.xovr_cal_q > cfg.xover_cal_q_max)).astype(np.int32)
    r_pw = (np.isfinite(rdata.p_width) & (rdata.p_width < cfg.prior_reach_width_min_m)).astype(np.int32)
    r_len = (np.isfinite(rdata.p_length) & (rdata.p_length < cfg.reach_length_min_m)).astype(np.int32)
    r_wse_out = (gross_bad_h | (np.isfinite(rdata.wse) & (wse_irls_w < 0.5))).astype(np.int32)
    r_wid_out = (np.isfinite(rdata.width) & (width_irls_w < 0.5)).astype(np.int32)
    r_slp_out = np.zeros(rdata.nt, dtype=np.int32)
    r_dxa_flag = (~np.isfinite(dxa_new)).astype(np.int32)

    with nc.Dataset(str(out_path), "w", format="NETCDF4") as ds:
        ds.setncattr("reach_id", np.int64(rdata.reach_id))
        ds.setncattr("module", "joint_wrmc")
        ds.setncattr("module_version", __version__)
        ds.setncattr("config_json", json.dumps(cfg.to_dict(), sort_keys=True))
        ds.setncattr("basin_id", str(basin_id))
        ds.setncattr("corridor_idx", int(corridor_idx))
        ds.setncattr("corridor_size", int(corridor_size))
        ds.setncattr("w_coupling_gain", float(cfg.w_coupling_gain))
        ds.setncattr("rank_shared", int(cfg.rank_shared))
        ds.setncattr("apply_monotonic_wse", int(cfg.apply_monotonic_wse))
        ds.setncattr("mask_ice_as_fill", int(cfg.mask_ice_as_fill))
        ds.setncattr("node_method", str(cfg.node_method))

        ds.createDimension("num_nodes", max(1, rdata.nx_nodes))
        ds.createDimension("time_steps", rdata.nt)

        v_nn = ds.createVariable("num_nodes", "i4", ("num_nodes",))
        v_nn.units = "number of nodes"
        v_nn[:] = np.arange(1, max(1, rdata.nx_nodes) + 1, dtype=np.int32)

        v_ts = ds.createVariable("time_steps", str, ("time_steps",))
        v_ts.units = "number of observations"
        for t, s in enumerate(time_strs):
            v_ts[t] = s

        # /reach group (backward compatible with prediagnostics)
        rg = ds.createGroup("reach")
        reach_flag_vars = {
            "ice_clim_f": r_ice,
            "dark_frac": r_dark,
            "x_trk_dist_flag": r_xtrk,
            "reach_q_b": r_bit,
            "xovr_cal_q": r_xovr,
            "prior_width_flag": r_pw,
            "reach_length_flag": r_len,
            "wse_r_u_flag": np.zeros(rdata.nt, dtype=np.int32),
            "slope_r_u_flag": np.zeros(rdata.nt, dtype=np.int32),
            "width_outliers": r_wid_out,
            "wse_outliers": r_wse_out,
            "slope_outliers": r_slp_out,
            "slope2_outliers": r_slp_out,
            "low_slope_flag": np.zeros(rdata.nt, dtype=np.int32),
            "d_x_area_flag": r_dxa_flag,
        }
        for name, arr in reach_flag_vars.items():
            v = rg.createVariable(name, "i4", ("time_steps",), fill_value=INT_FILL)
            v.flag_values = "0 1"
            v.flag_meanings = "not_overwritten overwritten"
            v[:] = arr

        # /node group (backward compatible with prediagnostics)
        ng = ds.createGroup("node")
        node_flag_names = [
            "ice_clim_f", "dark_frac", "x_trk_dist_flag", "node_q_b", "xovr_cal_q",
            "prior_width_flag", "width_outliers", "wse_outliers", "slope_outliers",
            "slope2_outliers", "low_slope_flag", "d_x_area_flag",
        ]
        for name in node_flag_names:
            v = ng.createVariable(name, "i4", ("num_nodes", "time_steps"), fill_value=INT_FILL)
            v.flag_values = "0 1"
            v.flag_meanings = "not_overwritten overwritten"
            if name in node_flags and node_flags[name].shape == (max(1, rdata.nx_nodes), rdata.nt):
                v[:] = node_flags[name]
            else:
                v[:] = np.zeros((max(1, rdata.nx_nodes), rdata.nt), dtype=np.int32)

        # /wrmc group (rich diagnostics & before/after provenance)
        wg = ds.createGroup("wrmc")
        wg.wqi_class = quality.label
        for name, value in asdict(quality).items():
            v = wg.createVariable(name, "f8", (), fill_value=FLOAT_FILL)
            v.units = "m" if name == "wse_resid_m" else "1"
            v.assignValue(value if np.isfinite(value) else FLOAT_FILL)
        if cfg.gap_diagnostics:
            gg = wg.createGroup("gaps")
            gg.nominal_coverage = 0.90
            gg.description = "Experimental interior gaps relative to screened RiverSP. Independent of node feedback."
            for name in GAP_FIELDS:
                v = gg.createVariable(name, "f8", ("time_steps",), fill_value=FLOAT_FILL)
                v.units = "m"
                if gaps is not None:
                    v[:] = _to_nc_float(gaps[name])

        wrmc_floats = {
            "wse_raw": rdata.wse,
            "wse_denoised": wse_new,
            "wse_pass_bias": wse_pass_bias,
            "wse_std": wse_std,
            "wse_irls_weight": wse_irls_w,
            "width_raw": rdata.width,
            "width_denoised": width_new,
            "logw_std": logw_std,
            "width_irls_weight": width_irls_w,
            "slope_denoised": slope_new,
            "d_x_area_denoised": dxa_new,
        }
        for name, arr in wrmc_floats.items():
            v = wg.createVariable(name, "f8", ("time_steps",), fill_value=FLOAT_FILL)
            v[:] = _to_nc_float(arr)

        repaired_h = ((~np.isfinite(rdata.wse)) & np.isfinite(wse_new)).astype(np.int32)
        repaired_w = ((~np.isfinite(rdata.width)) & np.isfinite(width_new)).astype(np.int32)
        for name, arr in [("repaired_wse_mask", repaired_h), ("repaired_width_mask", repaired_w)]:
            v = wg.createVariable(name, "i4", ("time_steps",), fill_value=INT_FILL)
            v[:] = arr

    return out_path
