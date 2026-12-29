"""Core Asymmetric Joint-WRMC solver, guarded smooth monotonicity, and derived
physical hydraulics (longitudinal slope, trapezoidal d_x_area, node consistency).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_banded

from .config import JointWRMCModuleConfig


def weighted_pava_decreasing(y: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact O(N) weighted Pool Adjacent Violators for non-increasing y[0] >= y[1] >= ..."""
    n = len(y)
    if n <= 1:
        return y.copy()
    y_arr = np.asarray(y, dtype=np.float64)
    if not np.any(np.diff(y_arr) > 0.0):
        return y_arr.copy()
    yl = y_arr.tolist()
    val = [0.0] * n
    cnt = [0] * n
    top = 0
    if w is None:
        for i in range(n):
            val[top] = yl[i]
            cnt[top] = 1
            top += 1
            while top >= 2 and val[top - 2] * cnt[top - 1] < val[top - 1] * cnt[top - 2]:
                val[top - 2] += val[top - 1]
                cnt[top - 2] += cnt[top - 1]
                top -= 1
        out = np.empty(n, dtype=np.float64)
        pos = 0
        for b in range(top):
            c = cnt[b]
            out[pos : pos + c] = val[b] / c
            pos += c
        return out

    wl = np.maximum(np.asarray(w, dtype=np.float64), 1e-8).tolist()
    wt = [0.0] * n
    for i in range(n):
        wi = wl[i]
        val[top] = yl[i] * wi
        wt[top] = wi
        cnt[top] = 1
        top += 1
        while top >= 2 and val[top - 2] * wt[top - 1] < val[top - 1] * wt[top - 2]:
            val[top - 2] += val[top - 1]
            wt[top - 2] += wt[top - 1]
            cnt[top - 2] += cnt[top - 1]
            top -= 1

    out = np.empty(n, dtype=np.float64)
    pos = 0
    for b in range(top):
        c = cnt[b]
        out[pos : pos + c] = val[b] / wt[b]
        pos += c
    return out


def solve_static_profile(weight_sum, rhs, penalty, reference):
    """Anchor the numerical ridge to the initial profile to preserve vertical datum."""
    ridge = 1e-6
    system = np.diag(weight_sum + ridge) + penalty
    return cho_solve(cho_factor(system), rhs + ridge * reference)


def build_second_diff_matrix(dist_out_km: np.ndarray, obstr_type: Optional[np.ndarray] = None) -> np.ndarray:
    """Distance-aware curvature (second-difference) matrix D2, broken across dams."""
    n = len(dist_out_km)
    if n < 3:
        return np.zeros((0, n), dtype=np.float64)
    s = np.asarray(dist_out_km[0] - dist_out_km, dtype=np.float64)
    ds = np.diff(s)
    med_ds = float(np.median(ds[ds > 0.01])) if np.any(ds > 0.01) else 10.0
    ds = np.where(ds > 0.05, ds, med_ds)
    h = ds / med_ds

    rows = []
    for i in range(1, n - 1):
        if obstr_type is not None and (obstr_type[i - 1] > 0 or obstr_type[i] > 0 or obstr_type[i + 1] > 0):
            continue
        h_l = h[i - 1]
        h_r = h[i]
        row = np.zeros(n, dtype=np.float64)
        denom = 0.5 * (h_l + h_r)
        row[i - 1] = 1.0 / (h_l * denom)
        row[i] = -(1.0 / h_l + 1.0 / h_r) / denom
        row[i + 1] = 1.0 / (h_r * denom)
        rows.append(row)
    return np.vstack(rows) if rows else np.zeros((0, n), dtype=np.float64)


def free_flowing_segments(
    n: int,
    baseline_profile: np.ndarray,
    obstr_type: Optional[np.ndarray] = None,
    lakeflag: Optional[np.ndarray] = None,
    reach_type: Optional[np.ndarray] = None,
    guard_breaks: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (starts, ends) of contiguous free-flowing segments broken at dams/lakes/type=5/inversions."""
    if n <= 1 or not guard_breaks:
        return np.array([0]), np.array([n])
    is_break = np.zeros(n - 1, dtype=bool)
    if obstr_type is not None:
        is_break |= (obstr_type[:-1] > 0) | (obstr_type[1:] > 0)
    if lakeflag is not None:
        is_break |= (lakeflag[:-1] > 0) | (lakeflag[1:] > 0)
    if reach_type is not None:
        is_break |= (reach_type[:-1] == 5) | (reach_type[1:] == 5)
    is_break |= (baseline_profile[1:] - baseline_profile[:-1]) > 1.0
    split_pts = np.where(is_break)[0] + 1
    return np.concatenate([[0], split_pts]), np.concatenate([split_pts, [n]])


def slope_supported(observed: np.ndarray, obstr_type: np.ndarray) -> np.ndarray:
    """True for reaches whose dam-free run holds at least two observed reaches.

    The curvature penalty leaves any straight line free within a run. With a single observed reach the tilt comes
    only from the reference profile, which is flat past the last observation, so neighbour differences are not slopes.
    """
    dam = obstr_type > 0
    run = np.concatenate([[0], np.cumsum(dam[:-1] | dam[1:])])
    return np.bincount(run, weights=observed)[run] >= 2


def smooth_monotonic_project_matrix(
    Z: np.ndarray,
    dist_out_km: np.ndarray,
    obstr_type: Optional[np.ndarray] = None,
    lam_curv: float = 0.03,
    baseline_profile: Optional[np.ndarray] = None,
    lakeflag: Optional[np.ndarray] = None,
    reach_type: Optional[np.ndarray] = None,
    guard_breaks: bool = True,
    n_iter: int = 30,
) -> np.ndarray:
    """Guarded anomaly-curvature-regularized downhill monotonic projection (ADMM + PAVA)."""
    Z64 = np.asarray(Z, dtype=np.float64)
    nx, nt = Z64.shape
    if nx <= 1:
        return Z64.copy()

    m0_raw = np.median(Z64, axis=1) if baseline_profile is None else np.asarray(baseline_profile, dtype=np.float64)
    starts, ends = free_flowing_segments(nx, m0_raw, obstr_type, lakeflag, reach_type, guard_breaks)

    out = Z64.copy()
    for s0, s1 in zip(starts, ends):
        seg_n = int(s1 - s0)
        if seg_n <= 1:
            continue
        Z_seg = Z64[s0:s1, :]
        dist_seg = dist_out_km[s0:s1]
        ob_seg = None if obstr_type is None else obstr_type[s0:s1]
        m0_seg = weighted_pava_decreasing(m0_raw[s0:s1])

        if lam_curv <= 0.0:
            for t in range(nt):
                out[s0:s1, t] = weighted_pava_decreasing(Z_seg[:, t])
            continue

        D2 = build_second_diff_matrix(dist_seg, ob_seg)
        P = lam_curv * (D2.T @ D2) if D2.shape[0] > 0 else np.zeros((seg_n, seg_n), dtype=np.float64)
        Pm0 = P @ m0_seg
        rho = max(0.5, 2.0 * lam_curv)
        H = (1.0 + rho) * np.eye(seg_n, dtype=np.float64) + P
        cf = cho_factor(H)
        V = Z_seg.copy()
        viol0 = np.any(np.diff(V, axis=0) > 0.0, axis=0)
        for t in np.where(viol0)[0]:
            V[:, t] = weighted_pava_decreasing(V[:, t])
        U = np.zeros_like(Z_seg)
        rhs_base = Z_seg + Pm0[:, None]
        for _ in range(n_iter):
            X = cho_solve(cf, rhs_base + rho * (V - U))
            X_plus_U = X + U
            viol = np.any(np.diff(X_plus_U, axis=0) > 0.0, axis=0)
            V[:, ~viol] = X_plus_U[:, ~viol]
            for t in np.where(viol)[0]:
                V[:, t] = weighted_pava_decreasing(X_plus_U[:, t])
            diff_xv = X - V
            U += diff_xv
            if float(np.max(np.abs(diff_xv))) < 1e-5:
                break
        out[s0:s1, :] = V
    return out


def _solve_tridiag_sym(diag: np.ndarray, off_diag: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    n = len(diag)
    if n == 1:
        return rhs / max(float(diag[0]), 1e-12)
    ab = np.zeros((3, n), dtype=np.float64)
    ab[0, 1:] = off_diag
    ab[1, :] = diag
    ab[2, :-1] = off_diag
    return solve_banded((1, 1), ab, rhs)


def _temporal_laplacian_tridiag(t_days: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    nt = len(t_days)
    L_diag = np.zeros(nt, dtype=np.float64)
    if nt < 2:
        return L_diag, np.array([], dtype=np.float64)
    dt = np.maximum(np.diff(t_days), 1.0)
    t_edge = 14.0 / dt
    L_diag[:-1] += t_edge
    L_diag[1:] += t_edge
    return L_diag, -t_edge


def effective_wse_sigma(
    wse_u: np.ndarray,
    reach_q: np.ndarray,
    dark_frac: np.ndarray,
    xovr_cal_q: np.ndarray,
    ice_dyn_f: np.ndarray,
    obs_frac_n: np.ndarray,
) -> np.ndarray:
    """Effective per-observation WSE uncertainty (meters)."""
    sig = np.where(np.isfinite(wse_u) & (wse_u > 0.01) & (wse_u < 20.0), wse_u, 0.35)
    sig = np.clip(sig, 0.05, 5.0)
    q_mult = np.where(reach_q >= 3, 6.0, np.where(reach_q == 2, 2.5, np.where(reach_q == 1, 1.15, 1.0)))
    xovr_mult = np.where(xovr_cal_q >= 2, 2.5, np.where(xovr_cal_q == 1, 1.2, 1.0))
    ice_mult = np.where((ice_dyn_f >= 1) & (ice_dyn_f < 10), 3.0, 1.0)
    dark_c = np.where(np.isfinite(dark_frac) & (dark_frac >= 0.0) & (dark_frac <= 1.0), dark_frac, np.nan)
    dark_mult = np.where(np.isfinite(dark_c) & (dark_c > 0.4), 1.0 + 2.0 * (dark_c - 0.4), 1.0)
    of_c = np.where(np.isfinite(obs_frac_n) & (obs_frac_n >= 0.0) & (obs_frac_n <= 1.0), obs_frac_n, 1.0)
    of_mult = np.where(of_c < 0.25, 2.5, np.where(of_c < 0.5, 1.3, 1.0))
    return np.clip(sig * q_mult * xovr_mult * dark_mult * ice_mult * of_mult, 0.05, 15.0)


def effective_width_sigma(
    p_width: np.ndarray,
    reach_q: np.ndarray,
    dark_frac: np.ndarray,
    obs_frac_n: np.ndarray,
    ice_dyn_f: np.ndarray,
) -> np.ndarray:
    """Effective per-observation log(Width) uncertainty (dimensionless log-ratio)."""
    nx, nt = reach_q.shape
    pw = np.clip(np.where(np.isfinite(p_width) & (p_width > 5.0), p_width, 100.0), 15.0, 20000.0)
    sig = np.broadcast_to(np.clip(0.06 + 6.0 / pw, 0.06, 0.28)[:, None], (nx, nt)).copy()
    q_mult = np.where(reach_q >= 3, 5.0, np.where(reach_q == 2, 2.2, np.where(reach_q == 1, 1.15, 1.0)))
    dark = np.where(np.isfinite(dark_frac) & (dark_frac >= 0.0) & (dark_frac <= 1.0), dark_frac, 0.0)
    dark_mult = np.where(dark > 0.15, 1.0 + 3.5 * (dark - 0.15), 1.0)
    of = np.where(np.isfinite(obs_frac_n) & (obs_frac_n >= 0.0) & (obs_frac_n <= 1.0), obs_frac_n, 1.0)
    of_mult = np.where(of < 0.3, 4.0, np.where(of < 0.6, 2.2, np.where(of < 0.85, 1.4, 1.0)))
    ice_mult = np.where((ice_dyn_f >= 1) & (ice_dyn_f < 10), 3.0, 1.0)
    return np.clip(sig * q_mult * dark_mult * of_mult * ice_mult, 0.05, 3.0)


def _weighted_median_profile(Z: np.ndarray, obs: np.ndarray, W: np.ndarray, s: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    nx = Z.shape[0]
    mu = np.full(nx, np.nan, dtype=np.float64)
    for i in range(nx):
        m = obs[i]
        if m.any():
            vals = Z[i, m]
            wts = np.maximum(W[i, m], 1e-8)
            order = np.argsort(vals)
            cw = np.cumsum(wts[order])
            mu[i] = float(vals[order[np.searchsorted(cw, 0.5 * cw[-1])]])
    good = np.isfinite(mu)
    if good.sum() >= 2:
        mu[~good] = np.interp(s[~good], s[good], mu[good])
    elif good.sum() == 1:
        mu[~good] = mu[good][0]
    else:
        mu = fallback.copy()
    return mu


@dataclass
class CorridorArrays:
    t_days: np.ndarray        # (nt,) float64
    dist_out_km: np.ndarray   # (nx,) float64
    reach_len_km: np.ndarray  # (nx,) float64
    p_wse: np.ndarray         # (nx,) float64
    p_width: np.ndarray       # (nx,) float64
    p_slope: np.ndarray       # (nx,) float64 (m/m)
    obstr_type: np.ndarray    # (nx,) int32
    lakeflag: np.ndarray      # (nx,) int32
    reach_type: np.ndarray    # (nx,) int32
    wse: np.ndarray           # (nx, nt) float64
    wse_u: np.ndarray         # (nx, nt) float64
    width: np.ndarray         # (nx, nt) float64
    slope: np.ndarray         # (nx, nt) float64
    slope2: np.ndarray        # (nx, nt) float64
    reach_q: np.ndarray       # (nx, nt) int32
    dark_frac: np.ndarray     # (nx, nt) float64
    xovr_cal_q: np.ndarray    # (nx, nt) int32
    ice_clim_f: np.ndarray    # (nx, nt) int32
    ice_dyn_f: np.ndarray     # (nx, nt) int32
    obs_frac_n: np.ndarray    # (nx, nt) float64


def _solve_1d_huber_smoother(
    y: np.ndarray,
    obs: np.ndarray,
    sig: np.ndarray,
    L_diag: np.ndarray,
    L_off: np.ndarray,
    lam_t: float,
    delta_pos: float,
    delta_neg: np.ndarray | float,
    fallback_val: float,
    n_irls: int = 7,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """1D continuous-time tridiagonal Huber-IRLS smoother for singleton (N=1) reaches."""
    nt = len(y)
    if not obs.any():
        return np.full(nt, fallback_val, dtype=np.float64), np.zeros(nt, dtype=np.float64), float(np.median(sig))
    w_base = np.where(obs, 1.0 / (sig ** 2), 0.0)
    z = np.where(obs, y, 0.0)
    med = float(np.median(y[obs]))
    lam_eff = lam_t * float(np.median(w_base[obs])) * 0.25
    hw = np.where(obs, 1.0, 0.0)
    pred = np.full(nt, med, dtype=np.float64)
    for _ in range(n_irls):
        W = w_base * hw
        diag = W + lam_eff * L_diag + 1e-6
        rhs = W * (z - med)
        pred = med + _solve_tridiag_sym(diag, lam_eff * L_off, rhs)
        res = (z - pred) / sig
        d_lim = np.where(res < 0.0, delta_neg, delta_pos)
        ares = np.abs(res)
        hw = np.where(obs, np.where(ares <= d_lim, 1.0, d_lim / np.maximum(ares, 1e-8)), 0.0)
    emp_sig = float(1.4826 * np.median(np.abs((z - pred)[obs]))) if obs.sum() > 5 else float(np.median(sig[obs]))
    return pred, hw, max(emp_sig, 0.05)


def solve_corridor_joint_wrmc(
    cor: CorridorArrays,
    cfg: JointWRMCModuleConfig,
) -> Dict[str, np.ndarray]:
    """Run Asymmetric Joint-WRMC on a contiguous corridor (handles N=1, 2-3, and >=4 seamlessly)."""
    t0 = time.perf_counter()
    nx, nt = cor.wse.shape

    # Identify ice-contaminated cells (excluded from fitting AND masked as fill on output if configured)
    ice_clim_bad = (cor.ice_clim_f >= 0) & (cor.ice_clim_f > cfg.ice_clim_max)
    ice_dyn_bad = (cor.ice_dyn_f >= 0) & (cor.ice_dyn_f < 10) & (cor.ice_dyn_f > cfg.ice_dyn_max)
    ice_mask = ice_clim_bad | ice_dyn_bad

    # Gross blunder pre-screening (>50 m from reach median or SWORD p_wse)
    raw_h_fin = np.isfinite(cor.wse) & (cor.wse > -1000.0) & (cor.wse < 9000.0) & (~ice_mask)
    # Unsupported rows are common and have no median.
    supported = raw_h_fin.any(axis=1)
    med_h_raw = np.full((nx, 1), np.nan)
    med_h_raw[supported, 0] = np.nanmedian(
        np.where(raw_h_fin[supported], cor.wse[supported], np.nan), axis=1
    )
    pw_ok = np.isfinite(cor.p_wse) & (cor.p_wse > -500.0) & (cor.p_wse < 8500.0)
    gross_bad_h = raw_h_fin & (
        (np.isfinite(med_h_raw) & (np.abs(cor.wse - med_h_raw) > cfg.gross_blunder_m))
        | (pw_ok[:, None] & (np.abs(cor.wse - cor.p_wse[:, None]) > cfg.gross_blunder_m))
    )
    obs_h = raw_h_fin & (~gross_bad_h)
    obs_w = np.isfinite(cor.width) & (cor.width > 5.0) & (cor.width < 1e5) & (~ice_mask)

    sig_h = effective_wse_sigma(cor.wse_u, cor.reach_q, cor.dark_frac, cor.xovr_cal_q, cor.ice_dyn_f, cor.obs_frac_n)
    sig_w = effective_width_sigma(cor.p_width, cor.reach_q, cor.dark_frac, cor.obs_frac_n, cor.ice_dyn_f)

    dark = np.where(np.isfinite(cor.dark_frac) & (cor.dark_frac >= 0.0), cor.dark_frac, 0.0)
    of = np.where(np.isfinite(cor.obs_frac_n) & (cor.obs_frac_n >= 0.0), cor.obs_frac_n, 1.0)
    width_neg_risk = (dark > 0.20) | (of < 0.80) | ice_dyn_bad

    L_diag, L_off = _temporal_laplacian_tridiag(cor.t_days)
    Zw_raw = np.where(obs_w, np.log(np.maximum(cor.width, 5.0)), 0.0)
    Zh_obs = np.where(obs_h, cor.wse, 0.0)
    fallback_h = np.where(pw_ok, cor.p_wse, 0.0)
    fallback_w = np.log(np.clip(np.where(np.isfinite(cor.p_width), cor.p_width, 100.0), 10.0, 50000.0))

    # --- Singleton (N = 1) or single-date (T = 1) graceful fallback ---
    if nx == 1 or nt <= 1:
        wse_pred = np.zeros((nx, nt), dtype=np.float64)
        logw_pred = np.zeros((nx, nt), dtype=np.float64)
        wse_std = np.zeros((nx, nt), dtype=np.float64)
        logw_std = np.zeros((nx, nt), dtype=np.float64)
        hw_h_out = np.zeros((nx, nt), dtype=np.float64)
        hw_w_out = np.zeros((nx, nt), dtype=np.float64)
        for i in range(nx):
            ph, hwh, eh = _solve_1d_huber_smoother(
                Zh_obs[i], obs_h[i], sig_h[i], L_diag, L_off,
                lam_t=cfg.lam_t_shared, delta_pos=cfg.huber_delta_h, delta_neg=cfg.huber_delta_h,
                fallback_val=float(fallback_h[i]), n_irls=cfg.n_irls,
            )
            dneg_w = np.where(width_neg_risk[i], cfg.huber_delta_w_neg_dark, cfg.huber_delta_w_pos) if cfg.use_asymmetric_width_huber else cfg.huber_delta_w_pos
            pw, hww, ew = _solve_1d_huber_smoother(
                Zw_raw[i], obs_w[i], sig_w[i], L_diag, L_off,
                lam_t=cfg.lam_t_shared, delta_pos=cfg.huber_delta_w_pos, delta_neg=dneg_w,
                fallback_val=float(fallback_w[i]), n_irls=cfg.n_irls,
            )
            wse_pred[i] = ph
            logw_pred[i] = np.clip(pw, np.log(5.0), np.log(1e5))
            wse_std[i] = eh
            logw_std[i] = ew
            hw_h_out[i] = hwh
            hw_w_out[i] = hww
        v_sing = wse_pred[0] - float(np.median(wse_pred[0])) if nt > 0 else np.zeros(nt, dtype=np.float64)
        v_rms = float(np.sqrt(np.mean(v_sing ** 2))) if nt > 0 else 0.0
        V_s_sing = (v_sing / v_rms)[:, None] if v_rms > 1e-6 else np.zeros((nt, 1), dtype=np.float64)
        return {
            "wse_pred": wse_pred,
            "wse_std": wse_std,
            "wse_pass_bias": np.zeros((nx, nt), dtype=np.float64),
            "wse_irls_w": hw_h_out,
            "width_pred": np.exp(logw_pred),
            "logw_pred": logw_pred,
            "logw_std": logw_std,
            "width_irls_w": hw_w_out,
            "ice_mask": ice_mask,
            "gross_bad_h": gross_bad_h,
            "slope_supported": slope_supported(obs_h.any(axis=1), cor.obstr_type),
            "V_s": V_s_sing,
            "runtime_s": float(time.perf_counter() - t0),
        }

    # --- Multi-reach corridor (N >= 2) Asymmetric Joint-WRMC ---
    w_base_h = np.where(obs_h, 1.0 / (sig_h ** 2), 0.0)
    w_base_w = np.where(obs_w, 1.0 / (sig_w ** 2), 0.0)

    med_prec_h = float(np.median(w_base_h[obs_h])) if obs_h.any() else 1.0
    med_prec_w = float(np.median(w_base_w[obs_w])) if obs_w.any() else 1.0
    # Decoupled width-block scale factor (for width regularizers) vs coupling weight in shared V_s
    prec_w_to_h = med_prec_h / max(med_prec_w, 1e-8)
    w_vs_weight = max(0.0, cfg.w_coupling_gain) * prec_w_to_h

    s = cor.dist_out_km[0] - cor.dist_out_km
    x_norm = np.linspace(-1.0, 1.0, nx)
    D2 = build_second_diff_matrix(cor.dist_out_km, cor.obstr_type)
    P_x = D2.T @ D2 if D2.shape[0] > 0 else np.zeros((nx, nx), dtype=np.float64)

    mu_h = _weighted_median_profile(Zh_obs, obs_h, w_base_h, s, fallback_h)
    mu_w = _weighted_median_profile(Zw_raw, obs_w, w_base_w, s, fallback_w)

    reference_h, reference_w = mu_h.copy(), mu_w.copy()

    # Adaptive rank for small MetroMan sets (N=2..3) vs full corridors (N>=4)
    Ks = min(cfg.rank_shared if nx >= 4 else 2, max(1, nx - 1), max(1, nt - 1))
    Kph = cfg.rank_priv_h if (nx >= 4 and nt >= 6) else 0
    Kpw = cfg.rank_priv_w if (nx >= 4 and nt >= 6) else 0
    use_pb = cfg.use_pass_bias and (nx >= 4)

    def _init_U(k_dim: int) -> np.ndarray:
        if k_dim <= 0:
            return np.zeros((nx, 0), dtype=np.float64)
        U0 = np.zeros((nx, k_dim), dtype=np.float64)
        U0[:, 0] = 1.0
        if k_dim >= 2:
            U0[:, 1] = x_norm
        for k in range(2, k_dim):
            U0[:, k] = np.cos(k * np.pi * np.linspace(0.0, 1.0, nx))
        U0, _ = np.linalg.qr(U0)
        return U0 * np.sqrt(nx)

    U_hs = _init_U(Ks)
    U_ws = _init_U(Ks) * 0.2
    V_s = np.zeros((nt, Ks), dtype=np.float64)

    U_hp = _init_U(Kph)
    V_hp = np.zeros((nt, Kph), dtype=np.float64)
    U_wp = _init_U(Kpw) * 0.2
    V_wp = np.zeros((nt, Kpw), dtype=np.float64)

    alpha = np.zeros(nt, dtype=np.float64)
    beta = np.zeros(nt, dtype=np.float64)
    pass_bad_xovr = np.zeros(nt, dtype=bool)
    for t in range(nt):
        if obs_h[:, t].any():
            pass_bad_xovr[t] = bool(np.mean(cor.xovr_cal_q[obs_h[:, t], t] >= 2) > 0.3)
    lam_alpha = np.where(pass_bad_xovr, 1.0 / (0.35 ** 2), 1.0 / (cfg.pass_bias_sigma ** 2))
    lam_beta = np.where(pass_bad_xovr, 1.0 / (0.18 ** 2), 1.0 / (cfg.pass_tilt_sigma ** 2))

    # Initial robust weights
    r_h0 = np.where(obs_h, np.abs(Zh_obs - mu_h[:, None]), 0.0)
    hw_h = np.where(obs_h, np.minimum(1.0, 3.0 / np.maximum(r_h0, 1e-6)), 0.0)
    Wh = w_base_h * hw_h

    r_w0 = np.where(obs_w, Zw_raw - mu_w[:, None], 0.0)
    hw_w = np.where(obs_w, np.minimum(1.0, 0.8 / np.maximum(np.abs(r_w0), 1e-6)), 0.0)
    if cfg.use_asymmetric_width_huber:
        hw_w = np.where(obs_w & width_neg_risk & (r_w0 < -0.25), hw_w * 0.25, hw_w)
    Ww = w_base_w * hw_w

    # Decoupled width-block ridge/smoothness scaled cleanly to med_prec_w
    lam_u_w_scaled = cfg.lam_u_w * max(med_prec_w / max(med_prec_h, 1e-6), 0.25)

    for _it in range(cfg.n_irls):
        for _ in range(cfg.n_als_per_irls):
            # 1. Static baselines
            pred_h_dyn = U_hs @ V_s.T + (U_hp @ V_hp.T if Kph > 0 else 0.0) + alpha[None, :] + x_norm[:, None] * beta[None, :]
            mu_h = solve_static_profile(
                Wh.sum(axis=1), np.sum(Wh * (Zh_obs - pred_h_dyn), axis=1),
                cfg.lam_mu_h * P_x, reference_h,
            )

            pred_w_dyn = U_ws @ V_s.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0)
            mu_w = solve_static_profile(
                Ww.sum(axis=1), np.sum(Ww * (Zw_raw - pred_w_dyn), axis=1),
                cfg.lam_mu_w * P_x, reference_w,
            )

            Rh_base = Zh_obs - mu_h[:, None] - alpha[None, :] - x_norm[:, None] * beta[None, :] - (U_hp @ V_hp.T if Kph > 0 else 0.0)
            Rw_base = Zw_raw - mu_w[:, None] - (U_wp @ V_wp.T if Kpw > 0 else 0.0)

            # 2. Update shared temporal basis V_s (asymmetric coupling via w_vs_weight!)
            UVh = U_hs @ V_s.T
            UVw = U_ws @ V_s.T
            Ww_bal = Ww * w_vs_weight
            for k in range(Ks):
                UVh_m = UVh - np.outer(U_hs[:, k], V_s[:, k])
                UVw_m = UVw - np.outer(U_ws[:, k], V_s[:, k])
                uh_k = U_hs[:, k]
                uw_k = U_ws[:, k]
                diag_v = (
                    np.sum(Wh * (uh_k[:, None] ** 2), axis=0)
                    + np.sum(Ww_bal * (uw_k[:, None] ** 2), axis=0)
                    + cfg.lam_t_shared * L_diag
                    + cfg.lam_v_shared
                )
                rhs_v = (
                    np.sum(Wh * uh_k[:, None] * (Rh_base - UVh_m), axis=0)
                    + np.sum(Ww_bal * uw_k[:, None] * (Rw_base - UVw_m), axis=0)
                )
                v_new = _solve_tridiag_sym(diag_v, cfg.lam_t_shared * L_off, rhs_v)
                V_s[:, k] = v_new
                UVh = UVh_m + np.outer(uh_k, v_new)
                UVw = UVw_m + np.outer(uw_k, v_new)

            # 3. Update spatial loadings U_hs and U_ws
            UVh = U_hs @ V_s.T
            for k in range(Ks):
                UVh_m = UVh - np.outer(U_hs[:, k], V_s[:, k])
                vk = V_s[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                diag_u = np.sum(Wh * (vk[None, :] ** 2), axis=1) + cfg.lam_u_h
                lam_x_eff = cfg.lam_x_h * max(1.0, float(np.mean(diag_u)) * 0.05)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                U_hs[:, k] = cho_solve(cho_factor(H_u), np.sum(Wh * vk[None, :] * (Rh_base - UVh_m), axis=1))
                UVh = UVh_m + np.outer(U_hs[:, k], vk)

            UVw = U_ws @ V_s.T
            for k in range(Ks):
                UVw_m = UVw - np.outer(U_ws[:, k], V_s[:, k])
                vk = V_s[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                diag_u = np.sum(Ww * (vk[None, :] ** 2), axis=1) + lam_u_w_scaled
                lam_x_eff = cfg.lam_x_w * max(0.05, float(np.mean(diag_u)) * 0.02)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                U_ws[:, k] = cho_solve(cho_factor(H_u), np.sum(Ww * vk[None, :] * (Rw_base - UVw_m), axis=1))
                UVw = UVw_m + np.outer(U_ws[:, k], vk)

            # Normalize shared V_s columns to unit RMS
            for k in range(Ks):
                vrms = float(np.sqrt(np.mean(V_s[:, k] ** 2)))
                if vrms > 1e-6:
                    V_s[:, k] /= vrms
                    U_hs[:, k] *= vrms
                    U_ws[:, k] *= vrms

            # 4. Private modes (optional)
            if Kph > 0:
                Rh_p = Zh_obs - mu_h[:, None] - (U_hs @ V_s.T) - alpha[None, :] - x_norm[:, None] * beta[None, :]
                UVhp = U_hp @ V_hp.T
                for k in range(Kph):
                    UV_m = UVhp - np.outer(U_hp[:, k], V_hp[:, k])
                    uk = U_hp[:, k]
                    diag_v = np.sum(Wh * (uk[:, None] ** 2), axis=0) + cfg.lam_t_priv * L_diag + cfg.lam_v_priv
                    V_hp[:, k] = _solve_tridiag_sym(diag_v, cfg.lam_t_priv * L_off, np.sum(Wh * uk[:, None] * (Rh_p - UV_m), axis=0))
                    vk = V_hp[:, k]
                    if float(np.sum(vk ** 2)) > 1e-10:
                        diag_u = np.sum(Wh * (vk[None, :] ** 2), axis=1) + cfg.lam_u_h * 2.0
                        H_u = np.diag(diag_u) + cfg.lam_x_h * P_x
                        u_new = cho_solve(cho_factor(H_u), np.sum(Wh * vk[None, :] * (Rh_p - UV_m), axis=1))
                        rms = float(np.sqrt(np.mean(u_new ** 2)))
                        if rms > 1e-6:
                            u_new /= rms
                            V_hp[:, k] *= rms
                        U_hp[:, k] = u_new
                    UVhp = UV_m + np.outer(U_hp[:, k], V_hp[:, k])

            if Kpw > 0:
                Rw_p = Zw_raw - mu_w[:, None] - (U_ws @ V_s.T)
                UVwp = U_wp @ V_wp.T
                lam_t_wp = cfg.lam_t_priv * max(med_prec_w / max(med_prec_h, 1e-6), 0.25)
                lam_v_wp = cfg.lam_v_priv * max(med_prec_w / max(med_prec_h, 1e-6), 0.25)
                for k in range(Kpw):
                    UV_m = UVwp - np.outer(U_wp[:, k], V_wp[:, k])
                    uk = U_wp[:, k]
                    diag_v = np.sum(Ww * (uk[:, None] ** 2), axis=0) + lam_t_wp * L_diag + lam_v_wp
                    V_wp[:, k] = _solve_tridiag_sym(diag_v, lam_t_wp * L_off, np.sum(Ww * uk[:, None] * (Rw_p - UV_m), axis=0))
                    vk = V_wp[:, k]
                    if float(np.sum(vk ** 2)) > 1e-10:
                        diag_u = np.sum(Ww * (vk[None, :] ** 2), axis=1) + lam_u_w_scaled * 2.0
                        H_u = np.diag(diag_u) + cfg.lam_x_w * P_x
                        u_new = cho_solve(cho_factor(H_u), np.sum(Ww * vk[None, :] * (Rw_p - UV_m), axis=1))
                        rms = float(np.sqrt(np.mean(u_new ** 2)))
                        if rms > 1e-6:
                            u_new /= rms
                            V_wp[:, k] *= rms
                        U_wp[:, k] = u_new
                    UVwp = UV_m + np.outer(U_wp[:, k], V_wp[:, k])

            # 5. WSE-only pass bias & tilt
            if use_pb:
                Rh_sig = Zh_obs - mu_h[:, None] - (U_hs @ V_s.T) - (U_hp @ V_hp.T if Kph > 0 else 0.0)
                for t in range(nt):
                    wt = Wh[:, t]
                    if wt.sum() < 1e-8:
                        alpha[t] = 0.0
                        beta[t] = 0.0
                        continue
                    s0 = float(np.sum(wt))
                    s1 = float(np.sum(wt * x_norm))
                    s2 = float(np.sum(wt * (x_norm ** 2)))
                    r0 = float(np.sum(wt * Rh_sig[:, t]))
                    r1 = float(np.sum(wt * x_norm * Rh_sig[:, t]))
                    a11 = s0 + lam_alpha[t]
                    a12 = s1
                    a22 = s2 + lam_beta[t]
                    det = a11 * a22 - a12 * a12
                    alpha[t] = (a22 * r0 - a12 * r1) / det
                    beta[t] = (-a12 * r0 + a11 * r1) / det

        # 6. Update Huber IRLS weights (symmetric WSE, asymmetric Width)
        pred_h_all = mu_h[:, None] + U_hs @ V_s.T + (U_hp @ V_hp.T if Kph > 0 else 0.0) + alpha[None, :] + x_norm[:, None] * beta[None, :]
        res_h = np.abs(Zh_obs - pred_h_all) / sig_h
        hw_h = np.where(obs_h, np.where(res_h <= cfg.huber_delta_h, 1.0, cfg.huber_delta_h / np.maximum(res_h, 1e-8)), 0.0)
        Wh = w_base_h * hw_h

        pred_w_all = mu_w[:, None] + U_ws @ V_s.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0)
        signed_res_w = (Zw_raw - pred_w_all) / sig_w
        delta_w = np.where((signed_res_w < 0.0) & width_neg_risk, cfg.huber_delta_w_neg_dark, cfg.huber_delta_w_pos) if cfg.use_asymmetric_width_huber else cfg.huber_delta_w_pos
        ares_w = np.abs(signed_res_w)
        hw_w = np.where(obs_w, np.where(ares_w <= delta_w, 1.0, delta_w / np.maximum(ares_w, 1e-8)), 0.0)
        Ww = w_base_w * hw_w

    pass_bias_mat = alpha[None, :] + x_norm[:, None] * beta[None, :]
    Zh_fit = mu_h[:, None] + U_hs @ V_s.T + (U_hp @ V_hp.T if Kph > 0 else 0.0)
    if cfg.apply_monotonic_wse:
        wse_pred = smooth_monotonic_project_matrix(
            Zh_fit, cor.dist_out_km, obstr_type=cor.obstr_type, lam_curv=cfg.lam_curv_mono,
            baseline_profile=mu_h, lakeflag=cor.lakeflag, reach_type=cor.reach_type,
            guard_breaks=cfg.guard_monotonic, n_iter=30,
        )
    else:
        wse_pred = Zh_fit

    logw_pred = np.clip(mu_w[:, None] + U_ws @ V_s.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0), np.log(5.0), np.log(1e5))
    width_pred = np.exp(logw_pred)

    res_h_obs = np.abs((Zh_obs - wse_pred)[obs_h])
    emp_sig_h = float(1.4826 * np.median(res_h_obs)) if len(res_h_obs) > 10 else 0.25
    res_w_obs = np.abs((Zw_raw - logw_pred)[obs_w])
    emp_sig_w = float(1.4826 * np.median(res_w_obs)) if len(res_w_obs) > 10 else 0.12

    return {
        "wse_pred": wse_pred,
        "wse_std": np.full((nx, nt), max(emp_sig_h, 0.05), dtype=np.float64),
        "wse_pass_bias": pass_bias_mat,
        "wse_irls_w": hw_h,
        "width_pred": width_pred,
        "logw_pred": logw_pred,
        "logw_std": np.full((nx, nt), max(emp_sig_w, 0.05), dtype=np.float64),
        "width_irls_w": hw_w,
        "ice_mask": ice_mask,
        "gross_bad_h": gross_bad_h,
        "slope_supported": slope_supported(obs_h.any(axis=1), cor.obstr_type),
        "V_s": V_s,
        "runtime_s": float(time.perf_counter() - t0),
    }


def _measured_or_prior_slope(
    cor: CorridorArrays, i: int, L_diag: np.ndarray, L_off: np.ndarray, cfg: JointWRMCModuleConfig
) -> np.ndarray:
    """Temporally smoothed SWOT slope2 (or slope) of reach i; SWORD p_slope with fewer than three positive values."""
    lo, hi = cfg.min_slope_m_per_m, cfg.max_slope_m_per_m
    s2 = cor.slope2[i]
    raw = np.where(np.isfinite(s2) & (s2 > lo) & (s2 < hi), s2, cor.slope[i])
    obs = np.isfinite(raw) & (raw > lo) & (raw < hi)
    if obs.sum() < 3:
        return np.full(len(raw), np.clip(cor.p_slope[i], lo, hi), dtype=np.float64)
    log_s, _, _ = _solve_1d_huber_smoother(
        np.where(obs, np.log(np.maximum(raw, lo)), 0.0), obs, np.full(len(raw), 0.35, dtype=np.float64),
        L_diag, L_off, lam_t=cfg.lam_t_shared, delta_pos=2.0, delta_neg=2.0,
        fallback_val=float(np.log(max(cor.p_slope[i], lo))),
    )
    return np.clip(np.exp(log_s), lo, hi)


def compute_corridor_slopes(
    wse_pred: np.ndarray,
    cor: CorridorArrays,
    supported: np.ndarray,
    cfg: JointWRMCModuleConfig,
) -> np.ndarray:
    """Compute positive, low-noise longitudinal water surface slopes (m/m) from denoised WSE.

    Uses centered finite differences within each contiguous free-flowing segment (and one-sided differences at
    segment ends). Reaches alone in their segment, and reaches whose WSE profile rests on a single observed reach
    (`supported` false, see slope_supported), take SWOT's own slope instead.
    """
    nx, nt = wse_pred.shape
    slopes = np.zeros((nx, nt), dtype=np.float64)
    m0 = np.median(wse_pred, axis=1)
    starts, ends = free_flowing_segments(nx, m0, cor.obstr_type, cor.lakeflag, cor.reach_type, cfg.guard_monotonic)

    # Distance coordinate increasing downstream in meters
    s_m = (cor.dist_out_km[0] - cor.dist_out_km) * 1000.0
    len_m = np.maximum(cor.reach_len_km * 1000.0, 500.0)
    L_diag, L_off = _temporal_laplacian_tridiag(cor.t_days)

    for s0, s1 in zip(starts, ends):
        for i in range(s0, s1):
            if s1 - s0 == 1 or not supported[i]:
                slopes[i] = _measured_or_prior_slope(cor, i, L_diag, L_off, cfg)
                continue
            if i == s0:
                dx = max(abs(float(s_m[i + 1] - s_m[i])), 0.5 * (len_m[i] + len_m[i + 1]))
                slp = (wse_pred[i] - wse_pred[i + 1]) / dx
            elif i == s1 - 1:
                dx = max(abs(float(s_m[i] - s_m[i - 1])), 0.5 * (len_m[i - 1] + len_m[i]))
                slp = (wse_pred[i - 1] - wse_pred[i]) / dx
            else:
                dx = max(abs(float(s_m[i + 1] - s_m[i - 1])), 0.5 * len_m[i - 1] + len_m[i] + 0.5 * len_m[i + 1])
                slp = (wse_pred[i - 1] - wse_pred[i + 1]) / dx
            # Guard tiny flat PAVA plateaus with a gentle positive floor tied to SWORD p_slope
            floor_s = min(max(float(cor.p_slope[i]) * 0.25, cfg.min_slope_m_per_m), 1e-5)
            slopes[i] = np.clip(np.where(slp > floor_s, slp, floor_s), cfg.min_slope_m_per_m, cfg.max_slope_m_per_m)

    return slopes


def compute_consistent_dxa(
    wse: np.ndarray,
    width: np.ndarray,
    raw_dxa: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute trapezoidal cross-sectional area change d_x_area (m^2) consistent with (wse, width).

    Integrates dA = int W(h) dh along sorted valid elevations, then aligns the datum offset
    to the median difference against valid raw_dxa (or anchors to median stage if none exist).
    """
    nt = len(wse)
    out = np.full(nt, np.nan, dtype=np.float64)
    m = valid_mask & np.isfinite(wse) & np.isfinite(width) & (width > 0.0)
    if m.sum() == 0:
        return out
    if m.sum() == 1:
        out[m] = 0.0
        return out

    idx = np.where(m)[0]
    h = wse[idx]
    w = width[idx]
    order = np.argsort(h)
    hs = h[order]
    ws = w[order]

    da_sorted = np.zeros(len(hs), dtype=np.float64)
    da_sorted[1:] = np.cumsum(0.5 * (ws[:-1] + ws[1:]) * np.diff(hs))
    da = np.empty_like(da_sorted)
    da[order] = da_sorted

    # Align datum to SWOT's reference (median raw_dxa if available, else median stage)
    raw_ok = np.isfinite(raw_dxa[idx]) & (np.abs(raw_dxa[idx]) < 1e9)
    if raw_ok.sum() >= 5:
        offset = float(np.median(raw_dxa[idx][raw_ok] - da[raw_ok]))
        da = da + offset
    else:
        med_pos = len(hs) // 2
        da = da - float(da_sorted[med_pos])

    out[idx] = da
    return out
