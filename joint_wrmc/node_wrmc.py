"""Hierarchical Corridor -> Node Asymmetric Joint-WRMC solver (v3).

Stage 1 (corridor reach-level Joint-WRMC) provides corridor pass-bias correction and a
soft corridor hydrograph prior V_cor(t).
Stage 2 solves for denoised node WSE and log(Width) directly from each reach's
(N_node x N_t) observations with:
  - Physical KaRIn fit-only screening (out-of-swath xtrk, node_q >= 3, dark > 0.75, <5 pix),
  - Breakdown-resistant whole-pass blunder removal (15 m node screen + local-neighbor MAD,
    hard-zeroed from fitting so 20-35% layover passes never drag V_node),
  - Static mu_h outlier node filter (removes isolated bridge/canyon spikes causing >1 m RMSE),
  - Spearman-gated soft corridor prior + light temporal smoothness (preserves flood peaks
    and SIC4DVAR dry_area/wet_area while resisting corrupted Stage-1 reach WSE),
  - Non-negative width-stage slope (U_w[:, 0] >= 0) and lighter width shrinkage,
  - Strict downhill node monotonicity (>= 2e-6 m/m, preventing flat PAVA plateaus in BUSBOI),
  - Clean-pass output support gate (skips emitting /node/* on blundered or <15%-observed passes),
  - Stage-3 Node -> Reach feedback (returns full-coverage node-aggregated reach WSE & width
    so reach-based FLPEs MetroMan & HiVDI also benefit from clean node observations).
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

from .config import JointWRMCModuleConfig
from .io_nc import ReachSwotData, compute_node_updates
from .slopes import SwordNodeMeta
from .solver import (
    _solve_tridiag_sym,
    _temporal_laplacian_tridiag,
    _weighted_median_profile,
    compute_consistent_dxa,
    free_flowing_segments,
    smooth_monotonic_project_matrix,
    weighted_pava_decreasing,
)


def _build_node_second_diff(dist_out_km: np.ndarray) -> np.ndarray:
    """Distance-aware curvature matrix D2 for ~200 m SWORD nodes."""
    n = len(dist_out_km)
    if n < 3:
        return np.zeros((0, n), dtype=np.float64)
    s = np.asarray(dist_out_km[0] - dist_out_km, dtype=np.float64)
    ds = np.diff(s)
    pos = ds > 0.005
    med_ds = float(np.median(ds[pos])) if np.any(pos) else 0.2
    ds = np.where(ds > 0.02, ds, med_ds)
    h = ds / med_ds
    rows = np.zeros((n - 2, n), dtype=np.float64)
    for i in range(1, n - 1):
        h_l = h[i - 1]
        h_r = h[i]
        denom = 0.5 * (h_l + h_r)
        rows[i - 1, i - 1] = 1.0 / (h_l * denom)
        rows[i - 1, i] = -(1.0 / h_l + 1.0 / h_r) / denom
        rows[i - 1, i + 1] = 1.0 / (h_r * denom)
    return rows


def effective_node_wse_sigma(
    node_wse_u: np.ndarray,
    node_q: np.ndarray,
    node_q_b: np.ndarray,
    node_dark_frac: np.ndarray,
    node_xovr_cal_q: np.ndarray,
    node_n_good_pix: np.ndarray,
    node_xtrk_dist: np.ndarray,
    node_ice_dyn_f: np.ndarray,
    cfg: JointWRMCModuleConfig,
) -> np.ndarray:
    """Soft quality-weighted per-node WSE uncertainty (meters)."""
    sig = np.where(np.isfinite(node_wse_u) & (node_wse_u > 0.01) & (node_wse_u < 20.0), node_wse_u, 0.35)
    sig = np.clip(sig, 0.05, 5.0)
    q_mult = np.where(node_q >= 3, 6.5, np.where(node_q == 2, 2.8, np.where(node_q == 1, 1.2, 1.0)))
    bit_bad = (node_q_b >= 0) & ((node_q_b & cfg.target_bit_node) > 0)
    bit_mult = np.where(bit_bad, 2.5, 1.0)
    xovr_mult = np.where(node_xovr_cal_q >= 2, 2.5, np.where(node_xovr_cal_q == 1, 1.2, 1.0))
    ice_mult = np.where((node_ice_dyn_f >= 1) & (node_ice_dyn_f < 10), 3.0, 1.0)
    dark = np.where(np.isfinite(node_dark_frac) & (node_dark_frac >= 0.0) & (node_dark_frac <= 1.0), node_dark_frac, 0.0)
    dark_mult = np.where(dark > 0.35, 1.0 + 2.5 * (dark - 0.35), 1.0)
    pix_mult = np.where(
        (node_n_good_pix >= 0) & (node_n_good_pix < 5),
        4.0,
        np.where(
            (node_n_good_pix >= 0) & (node_n_good_pix < cfg.n_node_pix_min),
            2.0,
            np.where((node_n_good_pix >= 0) & (node_n_good_pix < 20), 1.25, 1.0),
        ),
    )
    xtrk_bad = np.isfinite(node_xtrk_dist) & (
        (node_xtrk_dist < cfg.cross_track_dist_min_m) | (node_xtrk_dist > cfg.cross_track_dist_max_m)
    )
    xtrk_mult = np.where(xtrk_bad, 2.0, 1.0)
    return np.clip(sig * q_mult * bit_mult * xovr_mult * dark_mult * ice_mult * pix_mult * xtrk_mult, 0.05, 20.0)


def effective_node_width_sigma(
    p_width_node: np.ndarray,
    node_q: np.ndarray,
    node_q_b: np.ndarray,
    node_dark_frac: np.ndarray,
    node_n_good_pix: np.ndarray,
    node_xtrk_dist: np.ndarray,
    node_ice_dyn_f: np.ndarray,
    cfg: JointWRMCModuleConfig,
) -> np.ndarray:
    """Soft quality-weighted per-node log(Width) uncertainty (dimensionless)."""
    m, nt = node_q.shape
    pw = np.clip(np.where(np.isfinite(p_width_node) & (p_width_node > 5.0), p_width_node, 100.0), 15.0, 20000.0)
    sig = np.broadcast_to(np.clip(0.08 + 8.0 / pw, 0.08, 0.35)[:, None], (m, nt)).copy()
    q_mult = np.where(node_q >= 3, 5.5, np.where(node_q == 2, 2.5, np.where(node_q == 1, 1.2, 1.0)))
    bit_bad = (node_q_b >= 0) & ((node_q_b & cfg.target_bit_node) > 0)
    bit_mult = np.where(bit_bad, 2.5, 1.0)
    dark = np.where(np.isfinite(node_dark_frac) & (node_dark_frac >= 0.0) & (node_dark_frac <= 1.0), node_dark_frac, 0.0)
    dark_mult = np.where(dark > 0.15, 1.0 + 4.0 * (dark - 0.15), 1.0)
    pix_mult = np.where(
        (node_n_good_pix >= 0) & (node_n_good_pix < 5),
        4.5,
        np.where(
            (node_n_good_pix >= 0) & (node_n_good_pix < cfg.n_node_pix_min),
            2.5,
            np.where((node_n_good_pix >= 0) & (node_n_good_pix < 20), 1.35, 1.0),
        ),
    )
    xtrk_bad = np.isfinite(node_xtrk_dist) & (
        (node_xtrk_dist < cfg.cross_track_dist_min_m) | (node_xtrk_dist > cfg.cross_track_dist_max_m)
    )
    xtrk_mult = np.where(xtrk_bad, 2.0, 1.0)
    ice_mult = np.where((node_ice_dyn_f >= 1) & (node_ice_dyn_f < 10), 3.0, 1.0)
    return np.clip(sig * q_mult * bit_mult * dark_mult * pix_mult * xtrk_mult * ice_mult, 0.06, 3.5)


def _build_corridor_prior(
    wse_reach_u: np.ndarray,
    width_reach_u: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Build centered, MAD/RMS-normalized corridor hydrograph prior v_cor0 (nt_u,),
    its scale s0, and non-negative reach width-stage slope u_w0_prior >= 0.
    """
    nt_u = len(wse_reach_u)
    fin_h = np.isfinite(wse_reach_u)
    if fin_h.any():
        med_h = float(np.median(wse_reach_u[fin_h]))
        h_anom = np.where(fin_h, wse_reach_u - med_h, 0.0)
    else:
        h_anom = np.zeros(nt_u, dtype=np.float64)

    s0 = float(np.sqrt(np.mean(h_anom ** 2)))
    if s0 > 1e-4:
        v0 = h_anom / s0
    else:
        s0 = 0.05
        v0 = np.zeros(nt_u, dtype=np.float64)

    fin_w = fin_h & np.isfinite(width_reach_u) & (width_reach_u > 5.0)
    u_w0_prior = 0.0
    if fin_w.sum() >= 3 and float(np.dot(v0[fin_w], v0[fin_w])) > 1e-6:
        lw = np.log(width_reach_u[fin_w])
        lw = lw - float(np.median(lw))
        u_w0_prior = float(np.dot(lw, v0[fin_w]) / np.dot(v0[fin_w], v0[fin_w]))
        # Enforce physical non-negative stage-width elasticity (>= 0)
        u_w0_prior = float(np.clip(u_w0_prior, 0.0, 1.25))

    return v0, s0, u_w0_prior


def _detect_whole_pass_node_blunders(
    H_corr: np.ndarray,
    obs_h: np.ndarray,
    mu_h: np.ndarray,
    days_u: np.ndarray,
    wse_r_u: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Breakdown-resistant detector for whole-pass node phase-unwrapping / layover blunders.

    Uses local temporal-neighbor MAD (immune even when 20-35% of passes are blundered)
    plus trimmed Tukey fences on non-jumping passes, while protecting real corridor-coherent
    flood peaks / drawdowns corroborated by Stage-1 reach WSE (`wse_r_u`) and coherent
    intra-reach node shifts.
    """
    nt_u = H_corr.shape[1]
    bad_day = np.zeros(nt_u, dtype=bool)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        anom = np.where(obs_h, H_corr - mu_h[:, None], np.nan)
        day_med = np.nanmedian(anom, axis=0)
        intra_mad = 1.4826 * np.nanmedian(np.abs(anom - day_med[None, :]), axis=0)
    fin_idx = np.where(np.isfinite(day_med))[0]
    if len(fin_idx) < 8:
        return bad_day

    # 1. Local temporal-neighbor deviation (immune to high contamination fractions!)
    dev = np.zeros(nt_u, dtype=np.float64)
    nbr_med = np.full(nt_u, np.nan, dtype=np.float64)
    for t in fin_idx:
        other = fin_idx[fin_idx != t]
        dt = np.abs(days_u[other] - days_u[t])
        within = other[dt <= 60.0]
        if len(within) >= 4:
            use = within
        else:
            k_nn = min(8, len(other))
            use = other[np.argsort(dt)[:k_nn]]
        nm = float(np.median(day_med[use]))
        nbr_med[t] = nm
        dev[t] = abs(float(day_med[t]) - nm)

    loc_mad = max(float(1.4826 * np.median(dev[fin_idx])), 0.35)
    jump_thresh = max(2.5, 4.0 * loc_mad)
    jump = np.zeros(nt_u, dtype=bool)
    jump[fin_idx] = dev[fin_idx] > jump_thresh

    # 2. Trimmed Tukey fences computed strictly on non-jumping passes
    keep_idx = fin_idx[~jump[fin_idx]]
    extreme = np.zeros(nt_u, dtype=bool)
    if len(keep_idx) >= 6:
        q25, q75 = np.quantile(day_med[keep_idx], [0.25, 0.75])
        iqr = max(float(q75 - q25), 0.35)
        extreme[fin_idx] = (day_med[fin_idx] < q25 - 3.5 * iqr) | (day_med[fin_idx] > q75 + 4.5 * iqr)

    # 3. Absolute sanity fence: > 10 m from trimmed median of non-jumping passes
    med_clean = float(np.median(day_med[keep_idx])) if len(keep_idx) >= 4 else float(np.median(day_med[fin_idx]))
    if len(keep_idx) >= 4:
        extreme[fin_idx] |= np.abs(day_med[fin_idx] - med_clean) > 10.0

    bad_day = jump | extreme

    # 4. Corridor-coherence rescue for real floods / drawdowns:
    # A genuine high-flow peak or drawdown shifts supported nodes coherently (tight intra-reach MAD
    # and >=50% supported-node coverage) AND agrees with Stage-1 corridor reach WSE (`wse_r_u`),
    # whereas phase-unwrapping / layover blunders exhibit high intra-reach scatter (MAD ~ 1.5-3 m).
    if wse_r_u is not None and bad_day.any():
        ref_idx = keep_idx if len(keep_idx) >= 4 else fin_idx
        ref_ok = ref_idx[np.isfinite(wse_r_u[ref_idx])]
        n_sup = max(int((obs_h.sum(axis=1) >= 5).sum()), 1)
        n_per_t = obs_h.sum(axis=0)
        if len(ref_ok) >= 4:
            offset = float(np.median(wse_r_u[ref_ok] - day_med[ref_ok]))
            r_anom = wse_r_u - offset
            for t in np.where(bad_day)[0]:
                if not (np.isfinite(day_med[t]) and np.isfinite(r_anom[t])):
                    continue
                amp_n = float(day_med[t] - med_clean)
                amp_r = float(r_anom[t] - med_clean)
                # Must move in the same direction as Stage-1 corridor WSE, stay physically
                # plausible (<= 15 m), match Stage-1 within max(2.0 m, 30% of amplitude),
                # have >=50% supported nodes observed, and show tight intra-reach coherence.
                same_sign = (amp_n * amp_r) > 0.0
                tol = max(2.0, 0.30 * abs(amp_n))
                cor_agree = same_sign and (abs(amp_n) <= 15.0) and (abs(day_med[t] - r_anom[t]) <= tol)
                mad_lim = min(1.0, max(0.35, 0.35 * abs(amp_n)))
                intra_ok = np.isfinite(intra_mad[t]) and (float(intra_mad[t]) <= mad_lim)
                frac_ok = (float(n_per_t[t]) / float(n_sup)) >= 0.50
                if cor_agree and intra_ok and frac_ok:
                    bad_day[t] = False

    return bad_day


def _detect_static_node_outliers(
    mu_h: np.ndarray,
    s_km: np.ndarray,
    p_wse_node: np.ndarray,
    obs_counts: np.ndarray,
    min_obs: int,
    thresh_m: float,
) -> np.ndarray:
    """Identify isolated static-elevation outlier nodes in mu_h (e.g., bridge/canyon spikes)
    that break longitudinal profile smoothness (>1 m RMSE in SAD and BUSBOI).

    Preserves genuinely curved smooth river profiles by requiring deviation from BOTH a
    robust linear trend AND a leave-one-out local neighbor median (window >= 11 nodes).
    """
    m = len(mu_h)
    out = np.zeros(m, dtype=bool)
    if thresh_m <= 0.0:
        return out
    sup = np.where((obs_counts >= min_obs) & np.isfinite(mu_h))[0]
    if len(sup) < 7:
        return out

    x = s_km[sup]
    y = mu_h[sup]

    # Robust IRLS linear profile along supported nodes
    xc = x - float(np.median(x))
    A = np.column_stack([np.ones_like(xc), xc])
    w = np.ones(len(sup), dtype=np.float64)
    coef = np.array([float(np.median(y)), 0.0], dtype=np.float64)
    for _ in range(6):
        Aw = A * w[:, None]
        ata = A.T @ Aw + np.diag([1e-6, 1e-6])
        coef = np.linalg.solve(ata, Aw.T @ y)
        res = np.abs(y - (A @ coef))
        w = np.where(res <= 1.0, 1.0, 1.0 / np.maximum(res, 1e-6))
    lin_pred = A @ coef

    # Leave-one-out local neighbor median (radius >= 5 -> immune to 2-3 node spike clusters!)
    rad = max(5, len(sup) // 8)
    loc_med = np.empty(len(sup), dtype=np.float64)
    for j in range(len(sup)):
        lo = max(0, j - rad)
        hi = min(len(sup), j + rad + 1)
        nbr = np.concatenate([y[lo:j], y[j + 1 : hi]])
        loc_med[j] = float(np.median(nbr)) if len(nbr) else y[j]

    lin_err = np.abs(y - lin_pred)
    loc_err = np.abs(y - loc_med)
    pw_sub = p_wse_node[sup]
    pw_err = np.where(np.isfinite(pw_sub), np.abs(y - pw_sub), 0.0)

    is_out = ((lin_err > thresh_m) & (loc_err > max(1.5, 0.6 * thresh_m))) | (
        np.isfinite(pw_sub) & (pw_err > 6.0) & (lin_err > thresh_m)
    )

    # Safety cap: never drop more than 35% of supported nodes (protects genuinely steep curved canyons)
    if is_out.sum() > int(0.35 * len(sup)):
        # Keep only the sharpest local spikes
        is_out = loc_err > max(thresh_m, 2.5)
        if is_out.sum() > int(0.35 * len(sup)):
            order = np.argsort(-loc_err)
            keep_n = int(0.35 * len(sup))
            mask_cap = np.zeros(len(sup), dtype=bool)
            mask_cap[order[:keep_n]] = True
            is_out &= mask_cap

    out[sup] = is_out
    return out


def _strict_smooth_monotonic_nodes(
    Z: np.ndarray,
    dist_out_km: np.ndarray,
    baseline_profile: np.ndarray,
    lake_arr: np.ndarray,
    cfg: JointWRMCModuleConfig,
) -> np.ndarray:
    """Guarded smooth downhill monotonic projection with tiny strict slope floor (>= min_mono_slope).

    Adding +eps*s_m before non-increasing projection and subtracting -eps*s_m afterward guarantees
    strictly decreasing WSE (y_i - y_{i+1} >= eps * ds_i) inside free-flowing segments so BUSBOI's
    strict FFD == -1 monotonicity test never rejects flat PAVA plateaus (< 2 cm over 10 km).
    """
    m = Z.shape[0]
    if m <= 1:
        return Z.copy()
    eps = max(0.0, float(cfg.node_min_mono_slope))
    if eps <= 0.0:
        return smooth_monotonic_project_matrix(
            Z, dist_out_km, obstr_type=None, lam_curv=cfg.node_lam_curv_mono,
            baseline_profile=baseline_profile, lakeflag=lake_arr, reach_type=None,
            guard_breaks=cfg.guard_monotonic, n_iter=25,
        )
    s_m = (dist_out_km[0] - dist_out_km) * 1000.0
    tilt = eps * s_m
    Z_tilted = Z + tilt[:, None]
    base_tilted = baseline_profile + tilt
    Y_tilted = smooth_monotonic_project_matrix(
        Z_tilted, dist_out_km, obstr_type=None, lam_curv=cfg.node_lam_curv_mono,
        baseline_profile=base_tilted, lakeflag=lake_arr, reach_type=None,
        guard_breaks=cfg.guard_monotonic, n_iter=25,
    )
    return Y_tilted - tilt[:, None]


def _compute_node_aggregated_reach_wse(
    H_sup: np.ndarray,
    s_km_sup: np.ndarray,
    s_mid_km: float,
) -> np.ndarray:
    """Evaluate longitudinal linear-fit reach midpoint WSE from supported nodes (SWOT convention)."""
    n_sup = H_sup.shape[0]
    if n_sup == 1:
        return H_sup[0].copy()
    # Clamp evaluation point inside supported node span to avoid extrapolation
    s_eval = float(np.clip(s_mid_km, float(np.min(s_km_sup)), float(np.max(s_km_sup))))
    x = s_km_sup - s_eval
    x_bar = float(np.mean(x))
    sxx = float(np.sum((x - x_bar) ** 2))
    if sxx < 1e-8:
        return np.mean(H_sup, axis=0)
    # Exact OLS intercept at s_eval is a fixed linear combination w_ols @ H_sup
    w_ols = (1.0 / n_sup) - x_bar * (x - x_bar) / sxx
    return w_ols @ H_sup


def compute_node_wrmc_with_feedback(
    rdata: ReachSwotData,
    wse_reach_new: np.ndarray,
    width_reach_new: np.ndarray,
    slope_reach_new: np.ndarray,
    ice_reach_mask: np.ndarray,
    cfg: JointWRMCModuleConfig,
    wse_pass_bias: Optional[np.ndarray] = None,
    V_s_reach: Optional[np.ndarray] = None,
    node_meta: Optional[SwordNodeMeta] = None,
    lakeflag: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Run v3 Soft-Prior Node-Driven Joint-WRMC and also return Stage-3 Node -> Reach feedback.

    Returns `(node_updates, node_flags, reach_feedback)` where `reach_feedback` is None if
    Stage-2 fell back or had insufficient clean passes, else a dict with:
      - `wse`: (nt,) full open-water node-aggregated reach midpoint WSE
      - `width`: (nt,) full open-water node-aggregated mean reach width
      - `n_clean_passes`: int count of passes with strong clean node support
    """
    nx, nt = rdata.nx_nodes, rdata.nt
    if nx == 0 or rdata.node_wse is None:
        return {}, {}, None

    reach_ok = np.isfinite(wse_reach_new) & np.isfinite(width_reach_new) & (~ice_reach_mask if cfg.mask_ice_as_fill else True)
    if not reach_ok.any():
        u, f = compute_node_updates(
            rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
        )
        return u, f, None

    # --- 1. Order nodes upstream -> downstream using SWORD /nodes dist_out ---
    if node_meta is not None and rdata.node_id is not None:
        pos = {int(n): k for k, n in enumerate(node_meta.node_id)}
        pairs = [
            (i, pos[int(n)])
            for i, n in enumerate(rdata.node_id)
            if int(n) in pos and np.isfinite(node_meta.dist_out_km[pos[int(n)]])
        ]
        if len(pairs) >= cfg.node_min_nodes:
            ii = np.array([p[0] for p in pairs], dtype=np.int64)
            kk = np.array([p[1] for p in pairs], dtype=np.int64)
            order = np.argsort(-node_meta.dist_out_km[kk], kind="stable")  # upstream first
            ii, kk = ii[order], kk[order]
            dist_out_km = node_meta.dist_out_km[kk].astype(np.float64)
            p_wse_node = node_meta.p_wse[kk].astype(np.float64)
            p_width_node = node_meta.p_width[kk].astype(np.float64)
        else:
            u, f = compute_node_updates(
                rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
            )
            return u, f, None
    else:
        if nx < cfg.node_min_nodes:
            u, f = compute_node_updates(
                rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
            )
            return u, f, None
        if rdata.node_id is not None:
            ii = np.argsort(-rdata.node_id, kind="stable").astype(np.int64)
        else:
            ii = np.arange(nx, dtype=np.int64)
        dist_out_km = (len(ii) - 1 - np.arange(len(ii), dtype=np.float64)) * 0.2
        p_wse_node = np.full(len(ii), np.nan, dtype=np.float64)
        if rdata.node_p_width is not None:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                p_width_node = np.nanmedian(rdata.node_p_width[ii], axis=1)
        else:
            p_width_node = np.full(len(ii), 100.0, dtype=np.float64)

    m = len(ii)
    if rdata.node_p_width is not None:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            pw_swot = np.nanmedian(rdata.node_p_width[ii], axis=1)
        p_width_node = np.where(np.isfinite(p_width_node) & (p_width_node > 5.0), p_width_node, pw_swot)
    r_pw_fin = rdata.p_width[np.isfinite(rdata.p_width) & (rdata.p_width > 5.0)]
    pw_fallback = float(np.median(r_pw_fin)) if len(r_pw_fin) else 100.0
    p_width_node = np.clip(np.where(np.isfinite(p_width_node) & (p_width_node > 5.0), p_width_node, pw_fallback), 10.0, 5e4)

    # --- 2. Deduplicate timestamps onto unique sorted calendar days ---
    td = rdata.t_days
    fin_t = np.where(np.isfinite(td))[0]
    if len(fin_t) < 3:
        u, f = compute_node_updates(
            rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
        )
        return u, f, None

    days_u = np.unique(np.round(td[fin_t])).astype(np.float64)
    nt_u = len(days_u)
    col_of_t = np.full(nt, -1, dtype=np.int64)

    n_ice_full = ((rdata.node_ice_clim_f >= 0) & (rdata.node_ice_clim_f > cfg.ice_clim_max)) | (
        (rdata.node_ice_dyn_f >= 0) & (rdata.node_ice_dyn_f < 10) & (rdata.node_ice_dyn_f > cfg.ice_dyn_max)
    )
    if cfg.mask_ice_as_fill:
        n_ice_full = n_ice_full | ice_reach_mask[None, :]

    raw_ok_count = (np.isfinite(rdata.node_wse[ii]) & (~n_ice_full[ii])).sum(axis=0)
    best_t_for_day: Dict[int, int] = {}
    for t in fin_t:
        j = int(np.searchsorted(days_u, np.round(td[t])))
        col_of_t[t] = j
        if j not in best_t_for_day or raw_ok_count[t] > raw_ok_count[best_t_for_day[j]]:
            best_t_for_day[j] = int(t)
    tsel = np.array([best_t_for_day[j] for j in range(nt_u)], dtype=np.int64)

    pb_full = (
        np.where(np.isfinite(wse_pass_bias), np.clip(wse_pass_bias, -1.0, 1.0), 0.0)
        if wse_pass_bias is not None
        else np.zeros(nt, dtype=np.float64)
    )
    H_raw = rdata.node_wse[ii][:, tsel].astype(np.float64)
    H_corr = H_raw - pb_full[tsel][None, :]
    W_raw = rdata.node_width[ii][:, tsel].astype(np.float64) if rdata.node_width is not None else np.full((m, nt_u), np.nan)
    n_ice_u = n_ice_full[ii][:, tsel]

    wse_r_u = wse_reach_new[tsel].astype(np.float64)
    wid_r_u = width_reach_new[tsel].astype(np.float64)

    # --- 3. Observation masks, physical KaRIn screening, & soft quality uncertainties ---
    def _slice_f(arr: Optional[np.ndarray], default: float = np.nan) -> np.ndarray:
        if arr is None:
            return np.full((m, nt_u), default, dtype=np.float64)
        return arr[ii][:, tsel].astype(np.float64)

    def _slice_i(arr: Optional[np.ndarray], default: int = -1) -> np.ndarray:
        if arr is None:
            return np.full((m, nt_u), default, dtype=np.int32)
        return arr[ii][:, tsel].astype(np.int32)

    nwse_u = _slice_f(rdata.node_wse_u, np.nan)
    nq = _slice_i(rdata.node_q, -1)
    nqb = _slice_i(rdata.node_q_b, -1)
    ndark = _slice_f(rdata.node_dark_frac, np.nan)
    nxovr = _slice_i(rdata.node_xovr_cal_q, -1)
    npix = _slice_i(rdata.node_n_good_pix, -1)
    nxtrk = _slice_f(rdata.node_xtrk_dist, np.nan)
    nice_dyn = _slice_i(rdata.node_ice_dyn_f, -999)

    # Physical fit-only screen for systematically biased KaRIn measurements
    phys_bad = (
        ((nq >= 0) & (nq > cfg.node_prefilter_q_max))
        | (np.isfinite(nxtrk) & ((nxtrk < cfg.cross_track_dist_min_m) | (nxtrk > cfg.cross_track_dist_max_m)))
        | (np.isfinite(ndark) & (ndark > cfg.node_prefilter_dark_max))
        | ((npix >= 0) & (npix < cfg.node_prefilter_min_pix))
    )
    if cfg.node_prefilter_q_b:
        phys_bad |= (nqb >= 0) & ((nqb & cfg.target_bit_node) > 0)
    if cfg.node_prefilter_xovr:
        phys_bad |= (nxovr >= 0) & (nxovr > cfg.xover_cal_q_max)

    raw_h_fin = np.isfinite(H_corr) & (H_corr > -1000.0) & (H_corr < 9000.0) & (~n_ice_u) & (~phys_bad)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        med_h_node = np.nanmedian(np.where(raw_h_fin, H_corr, np.nan), axis=1, keepdims=True)
    pw_ok = np.isfinite(p_wse_node) & (p_wse_node > -500.0) & (p_wse_node < 8500.0)
    blunder_lim = min(float(cfg.gross_blunder_m), float(cfg.node_gross_blunder_m))
    gross_bad_h = raw_h_fin & (
        (np.isfinite(med_h_node) & (np.abs(H_corr - med_h_node) > blunder_lim))
        | (pw_ok[:, None] & (np.abs(H_corr - p_wse_node[:, None]) > blunder_lim))
    )
    # Intra-reach phase-unwrapping screen (> 8 m from day-median node anomaly)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        h_tmp = np.where(raw_h_fin & (~gross_bad_h), H_corr, np.nan)
        node_med_tmp = np.nanmedian(h_tmp, axis=1, keepdims=True)
        day_anom_tmp = np.nanmedian(h_tmp - node_med_tmp, axis=0, keepdims=True)
        intra_blunder = np.isfinite(h_tmp) & np.isfinite(day_anom_tmp) & (np.abs((h_tmp - node_med_tmp) - day_anom_tmp) > 8.0)
    gross_bad_h = gross_bad_h | intra_blunder

    obs_h = raw_h_fin & (~gross_bad_h)
    obs_w = np.isfinite(W_raw) & (W_raw > 5.0) & (W_raw < 1e5) & (~n_ice_u) & (~phys_bad)

    if int(obs_h.sum()) < cfg.node_min_nodes * 3:
        u, f = compute_node_updates(
            rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
        )
        return u, f, None

    sig_h = effective_node_wse_sigma(nwse_u, nq, nqb, ndark, nxovr, npix, nxtrk, nice_dyn, cfg)
    sig_w = effective_node_width_sigma(p_width_node, nq, nqb, ndark, npix, nxtrk, nice_dyn, cfg)

    dark_clean = np.where(np.isfinite(ndark) & (ndark >= 0.0), ndark, 0.0)
    bit_bad_u = (nqb >= 0) & ((nqb & cfg.target_bit_node) > 0)
    width_neg_risk = (dark_clean > 0.20) | ((npix >= 0) & (npix < 15)) | (nq >= 2) | bit_bad_u

    # --- 4. Initial static profiles, static outlier-node removal, & whole-pass blunder zeroing ---
    s_km = dist_out_km[0] - dist_out_km
    D2 = _build_node_second_diff(dist_out_km)
    P_x = D2.T @ D2 if D2.shape[0] > 0 else np.zeros((m, m), dtype=np.float64)
    L_diag, L_off = _temporal_laplacian_tridiag(days_u)

    w_base_h = np.where(obs_h, 1.0 / (sig_h ** 2), 0.0)
    w_base_w = np.where(obs_w, 1.0 / (sig_w ** 2), 0.0)

    Zh_obs = np.where(obs_h, H_corr, 0.0)
    Zw_obs = np.where(obs_w, np.log(np.maximum(W_raw, 5.0)), 0.0)
    fallback_h = np.where(pw_ok, p_wse_node, float(np.nanmedian(wse_r_u)))
    fallback_w = np.log(p_width_node)

    mu_h = _weighted_median_profile(Zh_obs, obs_h, w_base_h, s_km, fallback_h)
    mu_w = _weighted_median_profile(Zw_obs, obs_w, w_base_w, s_km, fallback_w)

    # Remove isolated static-elevation outlier nodes BEFORE whole-pass blunder check & fitting
    static_out = _detect_static_node_outliers(
        mu_h, s_km, p_wse_node, obs_h.sum(axis=1), cfg.node_min_obs_per_node, cfg.node_static_outlier_m
    )
    if static_out.any():
        obs_h[static_out, :] = False
        w_base_h[static_out, :] = 0.0
        Zh_obs[static_out, :] = 0.0
        if int(obs_h.sum()) < cfg.node_min_nodes * 3:
            u, f = compute_node_updates(
                rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
            )
            return u, f, None
        mu_h = _weighted_median_profile(Zh_obs, obs_h, w_base_h, s_km, fallback_h)

    # Breakdown-resistant whole-pass blunder detection: HARD ZERO from fitting!
    whole_pass_bad = _detect_whole_pass_node_blunders(H_corr, obs_h, mu_h, days_u, wse_r_u=wse_r_u)
    if whole_pass_bad.any():
        obs_h[:, whole_pass_bad] = False
        w_base_h[:, whole_pass_bad] = 0.0
        Zh_obs[:, whole_pass_bad] = 0.0

    if int(obs_h.sum()) < cfg.node_min_nodes * 3:
        u, f = compute_node_updates(
            rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg, wse_pass_bias=wse_pass_bias
        )
        return u, f, None

    med_prec_h = float(np.median(w_base_h[obs_h])) if obs_h.any() else 1.0
    med_prec_w = float(np.median(w_base_w[obs_w])) if obs_w.any() else 1.0

    # Recompute clean initial mu_h after whole-pass blunder removal
    mu_h = _weighted_median_profile(Zh_obs, obs_h, w_base_h, s_km, fallback_h)

    # Soft corridor prior v_cor0 + Spearman agreement gate
    v_cor0, s0_cor, u_w0_prior = _build_corridor_prior(wse_r_u, wid_r_u)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        raw_day_anom = np.nanmedian(np.where(obs_h, H_corr - mu_h[:, None], np.nan), axis=0)
    n_sup_est = int((obs_h.sum(axis=1) >= cfg.node_min_obs_per_node).sum())
    min_clean_pass = max(3, int(np.ceil(cfg.node_min_clean_frac_per_pass * max(n_sup_est, cfg.node_min_nodes))))
    good_days = np.isfinite(raw_day_anom) & (obs_h.sum(axis=0) >= min_clean_pass) & (~whole_pass_bad)

    prior_trust = 1.0
    v_cor0_scaled = v_cor0.copy()
    if good_days.sum() >= 6:
        dn = raw_day_anom[good_days]
        dn_c = dn - float(np.median(dn))
        s0_node = float(np.sqrt(np.mean(dn_c ** 2)))
        s0 = max(s0_node, 0.05)
        vc = v_cor0[good_days]
        vc_c = vc - float(np.median(vc))
        if np.std(dn_c) > 1e-4 and np.std(vc_c) > 1e-4:
            # Spearman rank correlation is immune to residual outliers in either series!
            corr_nc = float(spearmanr(dn_c, vc_c)[0])
            if not np.isfinite(corr_nc) or corr_nc < 0.35:
                prior_trust = 0.03
            elif corr_nc < 0.70:
                prior_trust = float(((corr_nc - 0.35) / 0.35) ** 2)
            if prior_trust > 0.05:
                vc_scale = max(float(1.4826 * np.median(np.abs(vc_c))), float(np.sqrt(np.mean(vc_c ** 2))), 0.2)
                v_cor0_scaled = (v_cor0 - float(np.median(vc))) / vc_scale
    else:
        s0 = s0_cor

    K = min(1 + max(0, cfg.node_rank_local), max(1, m - 1), max(1, nt_u - 1))
    if m < 6 or nt_u < 6:
        K = 1

    V_node = np.zeros((nt_u, K), dtype=np.float64)
    if good_days.any():
        V_node[:, 0] = np.where(good_days, (raw_day_anom - float(np.median(raw_day_anom[good_days]))) / s0, v_cor0_scaled)
    else:
        V_node[:, 0] = v_cor0_scaled

    U_h = np.zeros((m, K), dtype=np.float64)
    U_h[:, 0] = s0
    U_h_prior = np.zeros((m, K), dtype=np.float64)
    U_h_prior[:, 0] = s0

    x_norm = np.linspace(-1.0, 1.0, m)
    if K >= 2:
        u1 = x_norm - float(np.mean(x_norm))
        u1 /= max(float(np.sqrt(np.mean(u1 ** 2))), 1e-6)
        U_h[:, 1] = u1 * 0.15
    for k in range(2, K):
        uk = np.cos(k * np.pi * np.linspace(0.0, 1.0, m))
        uk -= float(np.mean(uk))
        uk /= max(float(np.sqrt(np.mean(uk ** 2))), 1e-6)
        U_h[:, k] = uk * 0.10

    U_w = np.zeros((m, K), dtype=np.float64)
    U_w[:, 0] = max(0.0, u_w0_prior)
    U_w_prior = np.zeros((m, K), dtype=np.float64)
    U_w_prior[:, 0] = max(0.0, u_w0_prior)

    r_h0 = np.where(obs_h, np.abs(Zh_obs - (mu_h[:, None] + U_h @ V_node.T)), 0.0)
    hw_h = np.where(obs_h, np.minimum(1.0, 2.5 / np.maximum(r_h0, 1e-6)), 0.0)
    Wh = w_base_h * hw_h

    r_w0 = np.where(obs_w, Zw_obs - (mu_w[:, None] + U_w @ V_node.T), 0.0)
    hw_w = np.where(obs_w, np.minimum(1.0, 0.8 / np.maximum(np.abs(r_w0), 1e-6)), 0.0)
    if cfg.use_asymmetric_width_huber:
        hw_w = np.where(obs_w & width_neg_risk & (r_w0 < -0.25), hw_w * 0.25, hw_w)
    Ww = w_base_w * hw_w

    lam_u_h0 = cfg.node_lam_u_h * med_prec_h
    lam_u_w0 = cfg.node_lam_u_w * med_prec_w
    delta_h_node = max(1.0, float(cfg.node_huber_delta_h))

    # --- 5. Soft-Prior Node-Driven IRLS-ALS Solve ---
    for _it in range(cfg.node_n_irls):
        for _ in range(cfg.node_n_als_per_irls):
            UVh = U_h @ V_node.T
            H_mh = np.diag(np.sum(Wh, axis=1) + 1e-6) + cfg.lam_mu_h * P_x
            rhs_mh = np.sum(Wh * (Zh_obs - UVh), axis=1) + 1e-6 * fallback_h
            mu_h = cho_solve(cho_factor(H_mh), rhs_mh)

            UVw = U_w @ V_node.T
            H_mw = np.diag(np.sum(Ww, axis=1) + 1e-6) + cfg.lam_mu_w * P_x
            rhs_mw = np.sum(Ww * (Zw_obs - UVw), axis=1) + 1e-6 * fallback_w
            mu_w = cho_solve(cho_factor(H_mw), rhs_mw)

            # 5b. Update node-driven temporal factors V_node (one-way WSE -> Width)
            Rh = Zh_obs - mu_h[:, None]
            for k in range(K):
                uk = U_h[:, k]
                UVh_m = UVh - np.outer(uk, V_node[:, k])
                uk_sq = max(float(np.mean(uk ** 2)), 0.05 ** 2)
                one_node_w = med_prec_h * uk_sq

                if k == 0:
                    res_p = np.abs(V_node[:, 0] - v_cor0_scaled)
                    w_huber_p = np.where(res_p <= 0.6, 1.0, 0.6 / np.maximum(res_p, 1e-6))
                    lam_p_t = (cfg.node_lam_v_prior * prior_trust * one_node_w) * w_huber_p
                    lam_t_0 = cfg.node_lam_t * one_node_w
                    diag_v = np.sum(Wh * (uk[:, None] ** 2), axis=0) + lam_t_0 * L_diag + lam_p_t + 1e-5 * one_node_w
                    rhs_v = np.sum(Wh * uk[:, None] * (Rh - UVh_m), axis=0) + lam_p_t * v_cor0_scaled
                    v_new = _solve_tridiag_sym(diag_v, lam_t_0 * L_off, rhs_v)
                else:
                    scale_vk = max(1.0, float(m) * one_node_w * 0.15)
                    lam_t_k = cfg.node_lam_t_higher * scale_vk * 0.08
                    lam_v_k = cfg.node_lam_v_higher * scale_vk * 0.15
                    diag_v = np.sum(Wh * (uk[:, None] ** 2), axis=0) + lam_t_k * L_diag + lam_v_k
                    rhs_v = np.sum(Wh * uk[:, None] * (Rh - UVh_m), axis=0)
                    v_new = _solve_tridiag_sym(diag_v, lam_t_k * L_off, rhs_v)
                    v_new = v_new - float(np.mean(v_new))

                V_node[:, k] = v_new
                UVh = UVh_m + np.outer(uk, v_new)

            # 5c. Update node spatial loadings U_h and U_w
            for k in range(K):
                vk = V_node[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                UVh_m = UVh - np.outer(U_h[:, k], vk)
                lam_uk = lam_u_h0 if k == 0 else (2.5 * lam_u_h0)
                diag_u = np.sum(Wh * (vk[None, :] ** 2), axis=1) + lam_uk
                lam_x_eff = cfg.node_lam_x_h * max(1.0, float(np.mean(diag_u)) * 0.08)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                rhs_u = np.sum(Wh * vk[None, :] * (Rh - UVh_m), axis=1) + lam_uk * U_h_prior[:, k]
                u_new = cho_solve(cho_factor(H_u), rhs_u)
                if k >= 1:
                    u_new = u_new - float(np.mean(u_new))
                U_h[:, k] = u_new
                UVh = UVh_m + np.outer(u_new, vk)

            # Keep Mode 0 orientation positive (U_h[:, 0] > 0) and well-conditioned
            v0_rms = float(np.sqrt(np.mean(V_node[:, 0] ** 2)))
            if v0_rms > 1e-4:
                sgn0 = -1.0 if float(np.median(U_h[:, 0])) < 0.0 else 1.0
                V_node[:, 0] = (V_node[:, 0] * sgn0) / v0_rms
                U_h[:, 0] = (U_h[:, 0] * sgn0) * v0_rms
                U_h_prior[:, 0] = float(np.clip(np.median(U_h[:, 0]), 0.05, 50.0))
                vc_rms = float(np.sqrt(np.mean(v_cor0_scaled ** 2)))
                if vc_rms > 1e-4:
                    v_cor0_scaled = v_cor0_scaled / vc_rms
            for k in range(1, K):
                urms = float(np.sqrt(np.mean(U_h[:, k] ** 2)))
                if urms > 1e-6:
                    U_h[:, k] /= urms
                    V_node[:, k] *= urms

            # Update width spatial loadings U_w (enforcing physical non-negative U_w[:, 0] >= 0!)
            Rw = Zw_obs - mu_w[:, None]
            UVw = U_w @ V_node.T
            for k in range(K):
                vk = V_node[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                UVw_m = UVw - np.outer(U_w[:, k], vk)
                lam_uk = lam_u_w0 if k == 0 else (3.0 * lam_u_w0)
                diag_u = np.sum(Ww * (vk[None, :] ** 2), axis=1) + lam_uk
                lam_x_eff = cfg.node_lam_x_w * max(0.05, float(np.mean(diag_u)) * 0.04)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                rhs_u = np.sum(Ww * vk[None, :] * (Rw - UVw_m), axis=1) + lam_uk * U_w_prior[:, k]
                uw_new = cho_solve(cho_factor(H_u), rhs_u)
                if k == 0:
                    uw_new = np.maximum(uw_new, 0.0)
                U_w[:, k] = uw_new
                UVw = UVw_m + np.outer(uw_new, vk)

        # 5d. Update Huber IRLS weights (gentle node_huber_delta_h on WSE, asymmetric dark-water Width)
        H_pred_it = mu_h[:, None] + U_h @ V_node.T
        res_h = np.abs(Zh_obs - H_pred_it) / sig_h
        hw_h = np.where(obs_h, np.where(res_h <= delta_h_node, 1.0, delta_h_node / np.maximum(res_h, 1e-8)), 0.0)
        Wh = w_base_h * hw_h

        W_pred_it = mu_w[:, None] + U_w @ V_node.T
        signed_res_w = (Zw_obs - W_pred_it) / sig_w
        delta_w = (
            np.where((signed_res_w < 0.0) & width_neg_risk, cfg.huber_delta_w_neg_dark, cfg.huber_delta_w_pos)
            if cfg.use_asymmetric_width_huber
            else cfg.huber_delta_w_pos
        )
        ares_w = np.abs(signed_res_w)
        hw_w = np.where(obs_w, np.where(ares_w <= delta_w, 1.0, delta_w / np.maximum(ares_w, 1e-8)), 0.0)
        Ww = w_base_w * hw_w

    # --- 6. Identify supported non-outlier nodes & run strict smooth downhill monotonicity ---
    n_obs_h = obs_h.sum(axis=1)
    n_obs_w = obs_w.sum(axis=1)
    node_supported = (
        (~static_out)
        & (n_obs_h >= cfg.node_min_obs_per_node)
        & (n_obs_w >= min(3, cfg.node_min_obs_per_node))
    )

    H_fit = mu_h[:, None] + U_h @ V_node.T
    lake_arr = np.full(m, int(lakeflag), dtype=np.int32)
    H_pred = H_fit.copy()
    sup_idx = np.where(node_supported)[0]
    if cfg.node_apply_monotonic_wse and len(sup_idx) >= 2:
        # Project ONLY over supported non-outlier nodes so blanked outlier nodes cannot distort neighbors!
        H_pred[sup_idx] = _strict_smooth_monotonic_nodes(
            H_fit[sup_idx], dist_out_km[sup_idx], mu_h[sup_idx], lake_arr[sup_idx], cfg
        )

    logw_pred = np.clip(mu_w[:, None] + U_w @ V_node.T, np.log(5.0), np.log(1e5))

    # --- 7. SIC4DVAR z_bed low-flow guardrail + width extrapolation guardrail ---
    h_ref_u = np.median(H_pred[sup_idx], axis=0) if len(sup_idx) > 0 else np.median(H_pred, axis=0)
    if cfg.node_zbed_guard and len(sup_idx) > 0:
        clamped_any = False
        for k in sup_idx:
            clean_h = obs_h[k] & (hw_h[k] >= 0.5) & (~whole_pass_bad)
            if clean_h.sum() >= 3:
                h_pred_obs_min = float(np.min(H_pred[k, clean_h]))
                h_pred_obs_max = float(np.max(H_pred[k, clean_h]))
                ref_obs_min = float(np.min(h_ref_u[clean_h]))
                ref_obs_max = float(np.max(h_ref_u[clean_h]))
                unobs = ~clean_h
                if unobs.any():
                    allowed_drop = np.maximum(0.0, ref_obs_min - h_ref_u)
                    allowed_rise = np.maximum(0.0, h_ref_u - ref_obs_max)
                    lo_bound = h_pred_obs_min - allowed_drop - 0.05
                    hi_bound = h_pred_obs_max + allowed_rise + 0.10
                    before = H_pred[k, unobs]
                    after = np.clip(before, lo_bound[unobs], hi_bound[unobs])
                    if np.any(after != before):
                        H_pred[k, unobs] = after
                        clamped_any = True

            clean_w = obs_w[k] & (hw_w[k] >= 0.5)
            if clean_w.sum() >= 3:
                lw_min = float(np.min(logw_pred[k, clean_w]))
                lw_max = float(np.max(logw_pred[k, clean_w]))
                unobs_w = ~clean_w
                if unobs_w.any():
                    logw_pred[k, unobs_w] = np.clip(
                        logw_pred[k, unobs_w],
                        max(np.log(5.0), lw_min - 0.35),
                        min(np.log(1e5), lw_max + 0.35),
                    )

        if clamped_any and cfg.node_apply_monotonic_wse and len(sup_idx) >= 2:
            eps = max(0.0, float(cfg.node_min_mono_slope))
            s_m_sup = (dist_out_km[sup_idx[0]] - dist_out_km[sup_idx]) * 1000.0
            tilt = eps * s_m_sup
            H_sup = H_pred[sup_idx] + tilt[:, None]
            starts, ends = free_flowing_segments(len(sup_idx), mu_h[sup_idx] + tilt, None, lake_arr[sup_idx], None, cfg.guard_monotonic)
            for s0_seg, s1_seg in zip(starts, ends):
                if s1_seg - s0_seg <= 1:
                    continue
                for t_u in range(nt_u):
                    H_sup[s0_seg:s1_seg, t_u] = weighted_pava_decreasing(H_sup[s0_seg:s1_seg, t_u])
            H_pred[sup_idx] = H_sup - tilt[:, None]

    W_pred = np.exp(logw_pred)

    # --- 8. Clean-pass support gate for /node/* output ---
    n_clean_per_u = obs_h[sup_idx].sum(axis=0) if len(sup_idx) > 0 else np.zeros(nt_u, dtype=np.int64)
    min_nodes_pass = max(3, int(np.ceil(cfg.node_min_clean_frac_per_pass * len(sup_idx)))) if len(sup_idx) > 0 else 3
    pass_supported_u = (~whole_pass_bad) & (n_clean_per_u >= min_nodes_pass)
    n_clean_passes = int(pass_supported_u.sum())

    # Narrow-reach quality guard: block blunder-dominated narrow reaches with too few clean passes
    # or implausible >15 m denoised stage swing on small channels (< 60 m wide)
    med_pw_reach = float(np.median(p_width_node[sup_idx])) if len(sup_idx) > 0 else pw_fallback
    denoised_rng = float(np.ptp(h_ref_u[pass_supported_u])) if n_clean_passes >= 2 else 0.0
    reach_nodes_usable = (
        (len(sup_idx) >= cfg.node_min_nodes)
        and (n_clean_passes >= cfg.min_usable_obs)
        and (not (med_pw_reach < 60.0 and denoised_rng > 15.0))
    )

    # --- 9. Scatter /node/* onto original (nx, nt) layout ---
    node_wse_new = np.full((nx, nt), np.nan, dtype=np.float64)
    node_width_new = np.full((nx, nt), np.nan, dtype=np.float64)
    n_wse_out = np.zeros((nx, nt), dtype=np.int32)
    n_wid_out = np.zeros((nx, nt), dtype=np.int32)

    has_col = col_of_t >= 0
    if reach_nodes_usable:
        pass_ok_t = np.zeros(nt, dtype=bool)
        pass_ok_t[has_col] = pass_supported_u[col_of_t[has_col]]
        if cfg.node_output_policy == "observed":
            day_has_raw = np.any(np.isfinite(rdata.node_wse) & (~n_ice_full), axis=0)
            time_keep = has_col & reach_ok & pass_ok_t & day_has_raw
        else:
            time_keep = has_col & reach_ok & pass_ok_t

        t_idx_keep = np.where(time_keep)[0]
        if len(t_idx_keep) > 0:
            jj = col_of_t[t_idx_keep]
            orig_nodes = ii[sup_idx]
            node_wse_new[np.ix_(orig_nodes, t_idx_keep)] = H_pred[np.ix_(sup_idx, jj)]
            node_width_new[np.ix_(orig_nodes, t_idx_keep)] = W_pred[np.ix_(sup_idx, jj)]

    if cfg.mask_ice_as_fill:
        node_wse_new[n_ice_full] = np.nan
        node_width_new[n_ice_full] = np.nan

    # Confluence 4.0.0 BUSBOI bug workaround (fit_hydraulics.R:118): Hobs[, -integer(0)] -> 0 cols
    if cfg.node_busboi_compat and nt >= 6 and reach_nodes_usable:
        valid_per_t = np.isfinite(node_wse_new).sum(axis=0)
        if int((valid_per_t < 10).sum()) == 0:
            raw_clean_per_t = (np.isfinite(rdata.node_wse) & (~n_ice_full)).sum(axis=0).astype(np.float64)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                med_u_t = np.nanmedian(rdata.node_wse_u, axis=0) if rdata.node_wse_u is not None else np.zeros(nt)
            med_u_t = np.where(np.isfinite(med_u_t), med_u_t, 5.0)
            score_t = raw_clean_per_t - 1e-3 * np.clip(med_u_t, 0.0, 100.0)
            worst_t = int(np.argmin(score_t))
            node_wse_new[:, worst_t] = np.nan
            node_width_new[:, worst_t] = np.nan

    # Stage-3 Node -> Reach Feedback (full open-water coverage for MetroMan & HiVDI!)
    reach_feedback: Optional[Dict[str, np.ndarray]] = None
    if cfg.node_feedback_to_reach and reach_nodes_usable:
        s_mid = 0.5 * float(s_km[0] + s_km[-1])
        h_reach_u_fb = _compute_node_aggregated_reach_wse(H_pred[sup_idx], s_km[sup_idx], s_mid)
        w_reach_u_fb = np.mean(W_pred[sup_idx], axis=0)
        r_wse_fb = np.full(nt, np.nan, dtype=np.float64)
        r_wid_fb = np.full(nt, np.nan, dtype=np.float64)
        fb_keep = has_col & reach_ok
        if fb_keep.any():
            jj_fb = col_of_t[fb_keep]
            r_wse_fb[fb_keep] = h_reach_u_fb[jj_fb]
            r_wid_fb[fb_keep] = np.clip(w_reach_u_fb[jj_fb], 5.0, 1e5)
        reach_feedback = {
            "wse": r_wse_fb,
            "width": r_wid_fb,
            "n_clean_passes": np.int32(n_clean_passes),
        }

    # Record IRLS-detected outliers on observed timestamps
    if has_col.any():
        t_fin_all = np.where(has_col)[0]
        jj_all = col_of_t[t_fin_all]
        raw_obs_h_full = np.isfinite(rdata.node_wse[ii][:, t_fin_all]) & (~n_ice_full[ii][:, t_fin_all])
        h_diff = np.abs((rdata.node_wse[ii][:, t_fin_all] - pb_full[t_fin_all][None, :]) - H_pred[:, jj_all])
        out_h_sub = raw_obs_h_full & (h_diff > max(cfg.node_outlier_m, 1.5))
        n_wse_out[np.ix_(ii, t_fin_all)] = out_h_sub.astype(np.int32)

        if rdata.node_width is not None:
            raw_obs_w_full = np.isfinite(rdata.node_width[ii][:, t_fin_all]) & (rdata.node_width[ii][:, t_fin_all] > 1.0) & (~n_ice_full[ii][:, t_fin_all])
            lw_diff = np.abs(np.log(np.maximum(rdata.node_width[ii][:, t_fin_all], 5.0)) - logw_pred[:, jj_all])
            out_w_sub = raw_obs_w_full & (lw_diff > 0.65)
            n_wid_out[np.ix_(ii, t_fin_all)] = out_w_sub.astype(np.int32)

    node_slope_new = np.where(
        np.isfinite(node_wse_new) & np.isfinite(slope_reach_new)[None, :], slope_reach_new[None, :], np.nan
    )
    node_slope2_new = node_slope_new.copy()

    node_dxa_new = np.full((nx, nt), np.nan, dtype=np.float64)
    for k in range(nx):
        node_dxa_new[k] = compute_consistent_dxa(
            node_wse_new[k],
            node_width_new[k],
            rdata.node_dxa[k],
            (~n_ice_full[k]) & np.isfinite(node_wse_new[k]) & np.isfinite(node_width_new[k]),
        )

    n_dark = np.isfinite(rdata.node_dark_frac) & (rdata.node_dark_frac > cfg.dark_max)
    n_xtrk = np.isfinite(rdata.node_xtrk_dist) & (
        (rdata.node_xtrk_dist < cfg.cross_track_dist_min_m) | (rdata.node_xtrk_dist > cfg.cross_track_dist_max_m)
    )
    n_bit = (rdata.node_q_b >= 0) & ((rdata.node_q_b & cfg.target_bit_node) > 0)
    n_xovr = (rdata.node_xovr_cal_q >= 0) & (rdata.node_xovr_cal_q > cfg.xover_cal_q_max)
    n_pw = np.isfinite(rdata.node_p_width) & (rdata.node_p_width < cfg.prior_node_width_min_m)
    n_pix = (rdata.node_n_good_pix >= 0) & (rdata.node_n_good_pix < cfg.n_node_pix_min)

    updates = {
        "wse": node_wse_new,
        "width": node_width_new,
        "slope": node_slope_new,
        "slope2": node_slope2_new,
        "d_x_area": node_dxa_new,
    }
    flags = {
        "ice_clim_f": n_ice_full.astype(np.int32),
        "dark_frac": n_dark.astype(np.int32),
        "x_trk_dist_flag": n_xtrk.astype(np.int32),
        "node_q_b": n_bit.astype(np.int32),
        "xovr_cal_q": n_xovr.astype(np.int32),
        "prior_width_flag": n_pw.astype(np.int32),
        "width_outliers": n_wid_out,
        "wse_outliers": n_wse_out,
        "slope_outliers": np.zeros((nx, nt), dtype=np.int32),
        "slope2_outliers": np.zeros((nx, nt), dtype=np.int32),
        "low_slope_flag": np.zeros((nx, nt), dtype=np.int32),
        "d_x_area_flag": (~np.isfinite(node_dxa_new)).astype(np.int32),
        "good_pix_flag": n_pix.astype(np.int32),
    }
    return updates, flags, reach_feedback


def compute_node_wrmc_updates(
    rdata: ReachSwotData,
    wse_reach_new: np.ndarray,
    width_reach_new: np.ndarray,
    slope_reach_new: np.ndarray,
    ice_reach_mask: np.ndarray,
    cfg: JointWRMCModuleConfig,
    wse_pass_bias: Optional[np.ndarray] = None,
    V_s_reach: Optional[np.ndarray] = None,
    node_meta: Optional[SwordNodeMeta] = None,
    lakeflag: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Backward-compatible 2-tuple wrapper around `compute_node_wrmc_with_feedback`."""
    updates, flags, _ = compute_node_wrmc_with_feedback(
        rdata, wse_reach_new, width_reach_new, slope_reach_new, ice_reach_mask, cfg,
        wse_pass_bias=wse_pass_bias, V_s_reach=V_s_reach, node_meta=node_meta, lakeflag=lakeflag,
    )
    return updates, flags
