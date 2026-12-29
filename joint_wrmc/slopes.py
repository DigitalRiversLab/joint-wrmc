"""Alternative reach-slope sources: keep SWOT's measured slopes, or derive slopes from denoised node WSE.

The default ("corridor") slope is a finite difference of the denoised reach WSE between neighbouring reaches, or
SWOT's own slope where that profile rests on one observed reach (solver.compute_corridor_slopes). SWOT itself fits a line through the node WSE inside the reach; the "node"
source does the same after running joint_wrmc on the reach's node x day WSE matrix.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, Optional, Sequence

import netCDF4 as nc
import numpy as np

from .config import JointWRMCModuleConfig
from .io_nc import ReachSwotData
from .solver import (
    CorridorArrays,
    _solve_1d_huber_smoother,
    _temporal_laplacian_tridiag,
    solve_corridor_joint_wrmc,
)


@dataclasses.dataclass
class SwordNodeMeta:
    node_id: np.ndarray      # (n,) int64
    dist_out_km: np.ndarray  # (n,)
    node_len_km: np.ndarray  # (n,)
    p_wse: np.ndarray        # (n,)
    p_width: np.ndarray      # (n,)


def load_sword_node_meta(sword_nc: str | Path, reach_ids: Sequence[int]) -> Dict[int, SwordNodeMeta]:
    """SWORD /nodes attributes for the requested reaches, keyed by reach id."""
    wanted = np.array(sorted({int(r) for r in reach_ids}), dtype=np.int64)
    out: Dict[int, SwordNodeMeta] = {}
    with nc.Dataset(str(sword_nc), "r") as ds:
        if "nodes" not in ds.groups:
            return out
        g = ds.groups["nodes"]
        rid = np.asarray(np.ma.filled(g.variables["reach_id"][:], -1), dtype=np.int64)
        sel = np.where(np.isin(rid, wanted))[0]
        if not len(sel):
            return out

        def _f(name: str, default: float) -> np.ndarray:
            if name not in g.variables:
                return np.full(len(sel), default, dtype=np.float64)
            return np.asarray(np.ma.filled(g.variables[name][sel], default), dtype=np.float64)

        nid = np.asarray(np.ma.filled(g.variables["node_id"][sel], -1), dtype=np.int64)
        dist = _f("dist_out", np.nan) / 1000.0
        nlen = _f("node_length", 200.0) / 1000.0
        pw = _f("wse", np.nan)
        pw[(pw < -500.0) | (pw > 8500.0)] = np.nan
        pwd = _f("width", np.nan)
        r = rid[sel]
        for k in np.unique(r):
            m = r == k
            out[int(k)] = SwordNodeMeta(nid[m], dist[m], nlen[m], pw[m], pwd[m])
    return out


def _sorted_time_axis(t_days: np.ndarray):
    fin = np.isfinite(t_days)
    order = np.where(fin)[0][np.argsort(t_days[fin], kind="stable")]
    return order


def _smoothed_measured(raw: np.ndarray, meas: np.ndarray, t_days: np.ndarray, p_slope: float,
                       cfg: JointWRMCModuleConfig) -> np.ndarray:
    """Robust temporal smoother of the positive measured slopes in log space (gap filler)."""
    out = np.full(len(raw), np.nan, dtype=np.float64)
    fallback = float(np.clip(p_slope, cfg.min_slope_m_per_m, cfg.max_slope_m_per_m))
    order = _sorted_time_axis(t_days)
    if not len(order):
        return out
    pos = meas & (raw > cfg.min_slope_m_per_m)
    y = np.where(pos, np.log(np.maximum(raw, cfg.min_slope_m_per_m)), 0.0)[order]
    obs = pos[order]
    if obs.sum() < 3:
        out[order] = fallback
        return out
    L_diag, L_off = _temporal_laplacian_tridiag(t_days[order])
    pred, _, _ = _solve_1d_huber_smoother(
        y, obs, np.full(len(order), 0.35), L_diag, L_off, lam_t=cfg.lam_t_shared,
        delta_pos=2.0, delta_neg=2.0, fallback_val=float(np.log(fallback)),
    )
    out[order] = np.clip(np.exp(pred), cfg.min_slope_m_per_m, cfg.max_slope_m_per_m)
    return out


def measured_slopes(rd_fit: ReachSwotData, bad: np.ndarray, p_slope: float, cfg: JointWRMCModuleConfig):
    """(slope, slope2) on the reach's timestamps: SWOT's values where measured, smoothed fill elsewhere.

    `rd_fit` carries the pre-filtered observations; `bad` marks ice and gross-WSE timestamps.
    """
    res = []
    for raw in (rd_fit.slope, rd_fit.slope2):
        meas = np.isfinite(raw) & (np.abs(raw) <= cfg.max_slope_m_per_m) & ~bad
        s = _smoothed_measured(raw, meas, rd_fit.t_days, p_slope, cfg)
        s[meas] = raw[meas]
        res.append(s)
    return res[0], res[1]


def node_slopes(rd: ReachSwotData, nm: Optional[SwordNodeMeta], bad: np.ndarray, p_slope: float, lakeflag: int,
                cfg: JointWRMCModuleConfig) -> Optional[np.ndarray]:
    """Slope on the reach's timestamps from a node-level joint_wrmc fit; None if the reach has too few usable nodes.

    `bad` marks reach timestamps excluded from the fit (pre-filtered, ice, gross WSE blunder).
    """
    if nm is None or rd.node_wse is None or rd.node_id is None or rd.nx_nodes < cfg.node_min_nodes:
        return None
    pos = {int(n): k for k, n in enumerate(nm.node_id)}
    pairs = [(i, pos[int(n)]) for i, n in enumerate(rd.node_id) if int(n) in pos and np.isfinite(nm.dist_out_km[pos[int(n)]])]
    if len(pairs) < cfg.node_min_nodes:
        return None
    ii = np.array([p[0] for p in pairs])
    kk = np.array([p[1] for p in pairs])
    order = np.argsort(-nm.dist_out_km[kk], kind="stable")  # upstream first
    ii, kk = ii[order], kk[order]
    n = len(ii)

    # Day columns; of several passes on one day keep the one with the most node WSE values
    td = rd.t_days
    fin_t = np.where(np.isfinite(td))[0]
    if len(fin_t) < 3:
        return None
    days = np.unique(np.round(td[fin_t]))
    n_ok = np.isfinite(rd.node_wse[ii]).sum(axis=0)
    col = np.full(rd.nt, -1, dtype=np.int64)
    best: Dict[int, int] = {}
    for t in fin_t:
        j = int(np.searchsorted(days, np.round(td[t])))
        col[t] = j
        if j not in best or n_ok[t] > n_ok[best[j]]:
            best[j] = int(t)
    tsel = np.array([best[j] for j in range(len(days))])
    nt_c = len(days)

    def _m(a: Optional[np.ndarray], fill) -> np.ndarray:
        if a is None:
            return np.full((n, nt_c), fill)
        return np.asarray(a)[ii][:, tsel]

    wse = _m(rd.node_wse, np.nan).astype(np.float64)
    wse[:, bad[tsel]] = np.nan
    cor = CorridorArrays(
        t_days=days.astype(np.float64),
        dist_out_km=nm.dist_out_km[kk].astype(np.float64),
        reach_len_km=np.clip(nm.node_len_km[kk], 0.02, 2.0).astype(np.float64),
        p_wse=nm.p_wse[kk].astype(np.float64),
        p_width=np.clip(np.nan_to_num(nm.p_width[kk], nan=100.0), 5.0, 5e4).astype(np.float64),
        p_slope=np.full(n, p_slope, dtype=np.float64),
        obstr_type=np.zeros(n, dtype=np.int32),
        lakeflag=np.full(n, lakeflag, dtype=np.int32),
        reach_type=np.ones(n, dtype=np.int32),
        wse=wse,
        wse_u=_m(rd.node_wse_u, np.nan).astype(np.float64),
        width=_m(rd.node_width, np.nan).astype(np.float64),
        slope=np.full((n, nt_c), np.nan),
        slope2=np.full((n, nt_c), np.nan),
        reach_q=_m(rd.node_q, -1).astype(np.int32),
        dark_frac=_m(rd.node_dark_frac, np.nan).astype(np.float64),
        xovr_cal_q=_m(rd.node_xovr_cal_q, -1).astype(np.int32),
        ice_clim_f=_m(rd.node_ice_clim_f, -999).astype(np.int32),
        ice_dyn_f=_m(rd.node_ice_dyn_f, -999).astype(np.int32),
        obs_frac_n=np.full((n, nt_c), np.nan),
    )
    ncfg = dataclasses.replace(
        cfg,
        use_pass_bias=cfg.node_use_pass_bias,
        w_coupling_gain=0.0,
        lam_t_shared=cfg.node_lam_t_shared if cfg.node_lam_t_shared is not None else cfg.lam_t_shared,
        lam_t_priv=cfg.node_lam_t_priv if cfg.node_lam_t_priv is not None else cfg.lam_t_priv,
    )
    res = solve_corridor_joint_wrmc(cor, ncfg)
    h = res["wse_pred"]

    # Fit only through nodes the data actually support (edge nodes seen on few passes follow the prior)
    n_obs = (np.isfinite(wse) & ~res["gross_bad_h"]).sum(axis=1)
    use = n_obs >= max(3, 0.25 * n_obs.max())
    s_m = (cor.dist_out_km[0] - cor.dist_out_km) * 1000.0
    if use.sum() < cfg.node_min_nodes or np.ptp(s_m[use]) < 300.0:
        return None
    x = s_m[use] - s_m[use].mean()
    slp = -(x @ h[use]) / float(x @ x)  # positive when the downstream WSE is lower
    floor = min(max(p_slope * 0.25, cfg.min_slope_m_per_m), 1e-5)
    slp = np.clip(np.where(slp > floor, slp, floor), cfg.min_slope_m_per_m, cfg.max_slope_m_per_m)
    out = np.full(rd.nt, np.nan, dtype=np.float64)
    m = col >= 0
    out[m] = slp[col[m]]
    return out
