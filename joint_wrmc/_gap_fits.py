"""Fixed estimators for the optional calibrated gap product.

The calibration depends on these fits. In particular the height fit is
unprojected and the coupled width fit has its own private temporal mode.
The Confluence solver uses different regularization and node feedback.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .solver import (
    CorridorArrays,
    _solve_tridiag_sym,
    _temporal_laplacian_tridiag,
    _weighted_median_profile,
    build_second_diff_matrix,
    effective_width_sigma,
    solve_static_profile,
)


@dataclass(frozen=True)
class WRMCConfig:
    rank: int = 4
    huber_delta: float = 2.0      # in units of sigma_eff
    lam_mu: float = 1e-4          # tiny curvature prior on static mean only to bridge 0-obs reaches
    lam_x: float = 8.0            # curvature penalty on spatial anomaly modes U
    lam_u: float = 0.5            # ridge on U
    lam_t: float = 30.0           # continuous-time smoothness on V (days-scaled)
    lam_v: float = 0.2            # ridge on V
    pass_bias_sigma: float = 0.04 # tight prior (m) on well-calibrated passes (xovr_cal_q<=1); 0.35m on degraded passes
    pass_tilt_sigma: float = 0.03 # prior std (m over half-corridor) for per-pass tilt
    n_irls: int = 7
    n_als_per_irls: int = 2
    use_pass_bias: bool = True


def fit_height(data: CorridorArrays, obs: np.ndarray, sigma_in: np.ndarray) -> np.ndarray:
    """Fit WSE without slope projection, as used to train the interval model."""
    cfg = WRMCConfig()
    wse_in = data.wse
    nx, nt = wse_in.shape
    sig = np.clip(np.where(np.isfinite(sigma_in) & (sigma_in > 0.02), sigma_in, 0.35), 0.05, 15.0)
    w_base = np.where(obs, 1.0 / (sig ** 2), 0.0)

    # Distance coordinate & spatial curvature penalty
    s = data.dist_out_km[0] - data.dist_out_km
    x_norm = np.linspace(-1.0, 1.0, nx)
    D2 = build_second_diff_matrix(data.dist_out_km, data.obstr_type)
    P_x = D2.T @ D2 if D2.shape[0] > 0 else np.zeros((nx, nx), dtype=np.float64)

    L_diag, L_off = _temporal_laplacian_tridiag(data.t_days)
    mu = _weighted_median_profile(wse_in, obs, w_base, s, data.p_wse)
    mu_ref = mu.copy()

    # Initialize U with smooth spatial modes (constant + linear + cosine) -> deterministic & fast
    K = min(cfg.rank, max(1, nx - 1), max(1, nt - 1))
    U = np.zeros((nx, K), dtype=np.float64)
    U[:, 0] = 1.0
    if K >= 2:
        U[:, 1] = x_norm
    for k in range(2, K):
        U[:, k] = np.cos(k * np.pi * np.linspace(0.0, 1.0, nx))
    # Orthonormalize columns of U
    U, _ = np.linalg.qr(U)
    U *= np.sqrt(nx)  # unit RMS per column
    V = np.zeros((nt, K), dtype=np.float64)

    alpha = np.zeros(nt, dtype=np.float64)
    beta = np.zeros(nt, dtype=np.float64)

    # Per-pass prior precision for bias/tilt (looser when xovr_cal_q is poor)
    pass_bad_xovr = np.zeros(nt, dtype=bool)
    for t in range(nt):
        if obs[:, t].any():
            pass_bad_xovr[t] = bool(np.mean(data.xovr_cal_q[obs[:, t], t] >= 2) > 0.3)
    lam_alpha = np.where(pass_bad_xovr, 1.0 / (0.35 ** 2), 1.0 / (cfg.pass_bias_sigma ** 2))
    lam_beta = np.where(pass_bad_xovr, 1.0 / (0.18 ** 2), 1.0 / (cfg.pass_tilt_sigma ** 2))

    # Median-centered Z_obs (safe zeros where missing)
    Z_obs = np.where(obs, wse_in, 0.0)

    # Pre-scale spatial smoothness by typical number of passes per reach so lam_x is stable
    med_w_sum_x = float(np.median(w_base.sum(axis=1))) if nx > 0 else 10.0
    med_w_sum_x = max(med_w_sum_x, 1.0)
    # Initial robust weights (first iteration: downweight >5 m deviations from initial mu)
    r_init = np.where(obs, np.abs(Z_obs - mu[:, None]), 0.0)
    huber_w = np.where(obs, np.minimum(1.0, 3.0 / np.maximum(r_init, 1e-6)), 0.0)
    W = w_base * huber_w

    for it in range(cfg.n_irls):
        for _ in range(cfg.n_als_per_irls):
            # 1. Update static mean profile mu (tiny unscaled D2 penalty bridges 0-obs reaches without distorting knickpoints)
            pred_dyn = U @ V.T + alpha[None, :] + x_norm[:, None] * beta[None, :]
            rhs_mu = np.sum(W * (Z_obs - pred_dyn), axis=1)
            mu = solve_static_profile(np.sum(W, axis=1), rhs_mu, cfg.lam_mu * P_x, mu_ref)

            # Residual after static mean & pass bias
            R_base = Z_obs - mu[:, None] - alpha[None, :] - x_norm[:, None] * beta[None, :]

            # 2. Update V (coupled across time via continuous-time tridiagonal Laplacian)
            UV = U @ V.T
            for k in range(K):
                UV_minus_k = UV - np.outer(U[:, k], V[:, k])
                Rk = R_base - UV_minus_k
                u_k = U[:, k]
                diag_v = np.sum(W * (u_k[:, None] ** 2), axis=0) + cfg.lam_t * L_diag + cfg.lam_v
                off_v = cfg.lam_t * L_off
                rhs_v = np.sum(W * u_k[:, None] * Rk, axis=0)
                v_new = _solve_tridiag_sym(diag_v, off_v, rhs_v)
                V[:, k] = v_new
                UV = UV_minus_k + np.outer(u_k, v_new)

            # 3. Update U (spatially smooth along dist_out, broken at dams)
            for k in range(K):
                UV_minus_k = UV - np.outer(U[:, k], V[:, k])
                Rk = R_base - UV_minus_k
                v_k = V[:, k]
                v2_sum = float(np.sum(v_k ** 2))
                if v2_sum < 1e-10:
                    continue
                diag_u = np.sum(W * (v_k[None, :] ** 2), axis=1) + cfg.lam_u
                # Scale spatial smoothness with factor energy so all modes have balanced smoothness
                lam_x_eff = cfg.lam_x * max(1.0, np.mean(diag_u) * 0.05)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                rhs_u = np.sum(W * v_k[None, :] * Rk, axis=1)
                u_new = cho_solve(cho_factor(H_u), rhs_u)
                # Normalize U[:, k] to unit RMS and transfer scale to V[:, k]
                rms = float(np.sqrt(np.mean(u_new ** 2)))
                if rms > 1e-6:
                    u_new /= rms
                    V[:, k] *= rms
                U[:, k] = u_new
                UV = UV_minus_k + np.outer(u_new, V[:, k])

            # 4. Update nuisance pass bias & tilt (alpha_t, beta_t) independently per date
            if cfg.use_pass_bias:
                R_sig = Z_obs - mu[:, None] - (U @ V.T)
                for t in range(nt):
                    wt = W[:, t]
                    if wt.sum() < 1e-8:
                        alpha[t] = 0.0
                        beta[t] = 0.0
                        continue
                    s0 = float(np.sum(wt))
                    s1 = float(np.sum(wt * x_norm))
                    s2 = float(np.sum(wt * (x_norm ** 2)))
                    r0 = float(np.sum(wt * R_sig[:, t]))
                    r1 = float(np.sum(wt * x_norm * R_sig[:, t]))
                    a11 = s0 + lam_alpha[t]
                    a12 = s1
                    a22 = s2 + lam_beta[t]
                    det = a11 * a22 - a12 * a12
                    alpha[t] = (a22 * r0 - a12 * r1) / det
                    beta[t] = (-a12 * r0 + a11 * r1) / det

        # Update IRLS Huber weights on standardized residuals
        pred_all = mu[:, None] + U @ V.T + alpha[None, :] + x_norm[:, None] * beta[None, :]
        std_res = np.abs(Z_obs - pred_all) / sig
        huber_w = np.where(obs, np.where(std_res <= cfg.huber_delta, 1.0, cfg.huber_delta / np.maximum(std_res, 1e-8)), 0.0)
        W = w_base * huber_w

    # Clean hydrologic signal EXCLUDES nuisance pass bias/tilt (alpha, beta)
    return mu[:, None] + U @ V.T


@dataclass(frozen=True)
class JointWRMCConfig:
    rank_shared: int = 4
    rank_priv_h: int = 1
    rank_priv_w: int = 1
    use_asymmetric_width_huber: bool = True
    couple_channels: bool = True          # False => independent WSE and Width fits
    huber_delta_h: float = 2.0
    huber_delta_w_pos: float = 2.0
    huber_delta_w_neg_dark: float = 0.55  # tighter threshold for negative width bias under dark_frac / partial obs
    lam_mu_h: float = 1e-4
    lam_mu_w: float = 1e-4
    lam_x_h: float = 8.0
    lam_x_w: float = 0.25                 # weak spatial smoothing on width sensitivity (allows canyon/floodplain jumps)
    lam_u_h: float = 0.5
    lam_u_w: float = 0.8
    lam_t_shared: float = 28.0
    lam_t_priv: float = 45.0
    lam_v_shared: float = 0.2
    lam_v_priv: float = 1.5               # stronger shrinkage on private modes so shared modes absorb common flow
    w_coupling_gain: float = 0.65         # relative weight of width block in shared V_s update (auto-normalized)
    pass_bias_sigma: float = 0.04
    pass_tilt_sigma: float = 0.03
    n_irls: int = 7
    n_als_per_irls: int = 2
    use_pass_bias: bool = True


def fit_log_width(data: CorridorArrays, obs_h: np.ndarray, obs_w: np.ndarray,
                  sigma_h_in: np.ndarray, *, coupled: bool) -> np.ndarray:
    """Fit log width using either coupled or independent temporal factors."""
    cfg = JointWRMCConfig(couple_channels=coupled)
    wse_in, width_in = data.wse, data.width
    nx, nt = wse_in.shape
    Zw_raw = np.where(obs_w, np.log(np.maximum(width_in, 5.0)), 0.0)
    fallback_w = np.log(np.clip(data.p_width, 10.0, 50000.0))
    sig_h = np.clip(np.where(np.isfinite(sigma_h_in) & (sigma_h_in > 0.02), sigma_h_in, 0.35), 0.05, 15.0)
    sig_w = effective_width_sigma(data.p_width, data.reach_q, data.dark_frac, data.obs_frac_n, data.ice_dyn_f)
    w_base_h = np.where(obs_h, 1.0 / (sig_h ** 2), 0.0)
    w_base_w = np.where(obs_w, 1.0 / (sig_w ** 2), 0.0)

    # Auto-balance relative precision scales between WSE and Width in shared V_s update
    med_prec_h = float(np.median(w_base_h[obs_h])) if obs_h.any() else 1.0
    med_prec_w = float(np.median(w_base_w[obs_w])) if obs_w.any() else 1.0
    # Scale factor alpha_balance so width contributes cfg.w_coupling_gain * WSE precision per obs in V_s
    w_to_h_prec_ratio = cfg.w_coupling_gain * (med_prec_h / max(med_prec_w, 1e-8))

    # Geometry & operators
    s = data.dist_out_km[0] - data.dist_out_km
    x_norm = np.linspace(-1.0, 1.0, nx)
    D2 = build_second_diff_matrix(data.dist_out_km, data.obstr_type)
    P_x = D2.T @ D2 if D2.shape[0] > 0 else np.zeros((nx, nx), dtype=np.float64)

    L_diag, L_off = _temporal_laplacian_tridiag(data.t_days)

    # Dark-water / partial-swath indicator for asymmetric width Huber
    dark = np.where(np.isfinite(data.dark_frac) & (data.dark_frac >= 0.0), data.dark_frac, 0.0)
    of = np.where(np.isfinite(data.obs_frac_n) & (data.obs_frac_n >= 0.0), data.obs_frac_n, 1.0)
    width_neg_risk = (dark > 0.20) | (of < 0.80) | ((data.ice_dyn_f >= 1) & (data.ice_dyn_f < 10))

    # Initial static profiles
    Zh_obs = np.where(obs_h, wse_in, 0.0)
    mu_h = _weighted_median_profile(Zh_obs, obs_h, w_base_h, s, data.p_wse)
    mu_w = _weighted_median_profile(Zw_raw, obs_w, w_base_w, s, fallback_w)
    mu_h_ref, mu_w_ref = mu_h.copy(), mu_w.copy()

    # Characteristic scales for dimensionless normalization of shared V_s
    # Keep U_hs in meters and U_ws in log-width units; normalize V_s to unit RMS!
    Ks = min(cfg.rank_shared, max(1, nx - 1), max(1, nt - 1))
    Kph = cfg.rank_priv_h if cfg.couple_channels else 0
    Kpw = cfg.rank_priv_w if cfg.couple_channels else 0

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
    # For uncoupled baseline, V_sw is independent from V_s
    V_sw = np.zeros((nt, Ks), dtype=np.float64)

    U_hp = _init_U(Kph)
    V_hp = np.zeros((nt, Kph), dtype=np.float64)
    U_wp = _init_U(Kpw) * 0.2
    V_wp = np.zeros((nt, Kpw), dtype=np.float64)

    alpha = np.zeros(nt, dtype=np.float64)
    beta = np.zeros(nt, dtype=np.float64)
    pass_bad_xovr = np.zeros(nt, dtype=bool)
    for t in range(nt):
        if obs_h[:, t].any():
            pass_bad_xovr[t] = bool(np.mean(data.xovr_cal_q[obs_h[:, t], t] >= 2) > 0.3)
    lam_alpha = np.where(pass_bad_xovr, 1.0 / (0.35 ** 2), 1.0 / (cfg.pass_bias_sigma ** 2))
    lam_beta = np.where(pass_bad_xovr, 1.0 / (0.18 ** 2), 1.0 / (cfg.pass_tilt_sigma ** 2))

    # Initial robust weights
    r_h0 = np.where(obs_h, np.abs(Zh_obs - mu_h[:, None]), 0.0)
    Wh = w_base_h * np.where(obs_h, np.minimum(1.0, 3.0 / np.maximum(r_h0, 1e-6)), 0.0)

    r_w0 = np.where(obs_w, Zw_raw - mu_w[:, None], 0.0)
    w_init_thresh = 0.8
    Ww = w_base_w * np.where(obs_w, np.minimum(1.0, w_init_thresh / np.maximum(np.abs(r_w0), 1e-6)), 0.0)
    if cfg.use_asymmetric_width_huber:
        # Downweight initial severe negative dark-water drops immediately
        neg_init = obs_w & width_neg_risk & (r_w0 < -0.25)
        Ww = np.where(neg_init, Ww * 0.25, Ww)

    for _it in range(cfg.n_irls):
        for _ in range(cfg.n_als_per_irls):
            # 1. Update static means mu_h and mu_w
            Vh_cur = V_s
            Vw_cur = V_s if cfg.couple_channels else V_sw

            pred_h_dyn = U_hs @ Vh_cur.T + (U_hp @ V_hp.T if Kph > 0 else 0.0) + alpha[None, :] + x_norm[:, None] * beta[None, :]
            rhs_mh = np.sum(Wh * (Zh_obs - pred_h_dyn), axis=1)
            mu_h = solve_static_profile(np.sum(Wh, axis=1), rhs_mh, cfg.lam_mu_h * P_x, mu_h_ref)

            pred_w_dyn = U_ws @ Vw_cur.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0)
            rhs_mw = np.sum(Ww * (Zw_raw - pred_w_dyn), axis=1)
            mu_w = solve_static_profile(np.sum(Ww, axis=1), rhs_mw, cfg.lam_mu_w * P_x, mu_w_ref)

            Rh_base = Zh_obs - mu_h[:, None] - alpha[None, :] - x_norm[:, None] * beta[None, :] - (U_hp @ V_hp.T if Kph > 0 else 0.0)
            Rw_base = Zw_raw - mu_w[:, None] - (U_wp @ V_wp.T if Kpw > 0 else 0.0)

            # 2. Update temporal factors V_s (coupled or uncoupled)
            if cfg.couple_channels:
                UVh = U_hs @ V_s.T
                UVw = U_ws @ V_s.T
                Ww_bal = Ww * w_to_h_prec_ratio
                for k in range(Ks):
                    UVh_m = UVh - np.outer(U_hs[:, k], V_s[:, k])
                    UVw_m = UVw - np.outer(U_ws[:, k], V_s[:, k])
                    Rhk = Rh_base - UVh_m
                    Rwk = Rw_base - UVw_m
                    uh_k = U_hs[:, k]
                    uw_k = U_ws[:, k]
                    diag_v = (
                        np.sum(Wh * (uh_k[:, None] ** 2), axis=0)
                        + np.sum(Ww_bal * (uw_k[:, None] ** 2), axis=0)
                        + cfg.lam_t_shared * L_diag
                        + cfg.lam_v_shared
                    )
                    off_v = cfg.lam_t_shared * L_off
                    rhs_v = np.sum(Wh * uh_k[:, None] * Rhk, axis=0) + np.sum(Ww_bal * uw_k[:, None] * Rwk, axis=0)
                    v_new = _solve_tridiag_sym(diag_v, off_v, rhs_v)
                    V_s[:, k] = v_new
                    UVh = UVh_m + np.outer(uh_k, v_new)
                    UVw = UVw_m + np.outer(uw_k, v_new)
            else:
                # Separate V_s for WSE and V_sw for Width
                UVh = U_hs @ V_s.T
                for k in range(Ks):
                    UVh_m = UVh - np.outer(U_hs[:, k], V_s[:, k])
                    uh_k = U_hs[:, k]
                    diag_v = np.sum(Wh * (uh_k[:, None] ** 2), axis=0) + cfg.lam_t_shared * L_diag + cfg.lam_v_shared
                    rhs_v = np.sum(Wh * uh_k[:, None] * (Rh_base - UVh_m), axis=0)
                    V_s[:, k] = _solve_tridiag_sym(diag_v, cfg.lam_t_shared * L_off, rhs_v)
                    UVh = UVh_m + np.outer(uh_k, V_s[:, k])

                UVw = U_ws @ V_sw.T
                lam_t_w = cfg.lam_t_shared / max(w_to_h_prec_ratio, 1e-6)
                lam_v_w = cfg.lam_v_shared / max(w_to_h_prec_ratio, 1e-6)
                for k in range(Ks):
                    UVw_m = UVw - np.outer(U_ws[:, k], V_sw[:, k])
                    uw_k = U_ws[:, k]
                    diag_v = np.sum(Ww * (uw_k[:, None] ** 2), axis=0) + lam_t_w * L_diag + lam_v_w
                    rhs_v = np.sum(Ww * uw_k[:, None] * (Rw_base - UVw_m), axis=0)
                    V_sw[:, k] = _solve_tridiag_sym(diag_v, lam_t_w * L_off, rhs_v)
                    UVw = UVw_m + np.outer(uw_k, V_sw[:, k])

            # 3. Update spatial loadings U_hs and U_ws
            Vh_cur = V_s
            Vw_cur = V_s if cfg.couple_channels else V_sw

            UVh = U_hs @ Vh_cur.T
            for k in range(Ks):
                UVh_m = UVh - np.outer(U_hs[:, k], Vh_cur[:, k])
                vk = Vh_cur[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                diag_u = np.sum(Wh * (vk[None, :] ** 2), axis=1) + cfg.lam_u_h
                lam_x_eff = cfg.lam_x_h * max(1.0, float(np.mean(diag_u)) * 0.05)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                rhs_u = np.sum(Wh * vk[None, :] * (Rh_base - UVh_m), axis=1)
                U_hs[:, k] = cho_solve(cho_factor(H_u), rhs_u)
                UVh = UVh_m + np.outer(U_hs[:, k], vk)

            UVw = U_ws @ Vw_cur.T
            lam_u_w_eff = cfg.lam_u_w / max(w_to_h_prec_ratio, 1e-6)
            for k in range(Ks):
                UVw_m = UVw - np.outer(U_ws[:, k], Vw_cur[:, k])
                vk = Vw_cur[:, k]
                if float(np.sum(vk ** 2)) < 1e-10:
                    continue
                diag_u = np.sum(Ww * (vk[None, :] ** 2), axis=1) + lam_u_w_eff
                lam_x_eff = cfg.lam_x_w * max(0.05, float(np.mean(diag_u)) * 0.02)
                H_u = np.diag(diag_u) + lam_x_eff * P_x
                rhs_u = np.sum(Ww * vk[None, :] * (Rw_base - UVw_m), axis=1)
                U_ws[:, k] = cho_solve(cho_factor(H_u), rhs_u)
                UVw = UVw_m + np.outer(U_ws[:, k], vk)

            # Renormalize shared V_s columns to unit RMS (keeping U_hs and U_ws scaled cleanly!)
            if cfg.couple_channels:
                for k in range(Ks):
                    vrms = float(np.sqrt(np.mean(V_s[:, k] ** 2)))
                    if vrms > 1e-6:
                        V_s[:, k] /= vrms
                        U_hs[:, k] *= vrms
                        U_ws[:, k] *= vrms
            else:
                for k in range(Ks):
                    urms = float(np.sqrt(np.mean(U_hs[:, k] ** 2)))
                    if urms > 1e-6:
                        U_hs[:, k] /= urms
                        V_s[:, k] *= urms
                    wrms = float(np.sqrt(np.mean(U_ws[:, k] ** 2)))
                    if wrms > 1e-6:
                        U_ws[:, k] /= wrms
                        V_sw[:, k] *= wrms

            # 4. Update channel-private modes (captures WSE-only tilts or Width-only vegetation/overbank modes)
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
                lam_t_wp = cfg.lam_t_priv / max(w_to_h_prec_ratio, 1e-6)
                lam_v_wp = cfg.lam_v_priv / max(w_to_h_prec_ratio, 1e-6)
                for k in range(Kpw):
                    UV_m = UVwp - np.outer(U_wp[:, k], V_wp[:, k])
                    uk = U_wp[:, k]
                    diag_v = np.sum(Ww * (uk[:, None] ** 2), axis=0) + lam_t_wp * L_diag + lam_v_wp
                    V_wp[:, k] = _solve_tridiag_sym(diag_v, lam_t_wp * L_off, np.sum(Ww * uk[:, None] * (Rw_p - UV_m), axis=0))
                    vk = V_wp[:, k]
                    if float(np.sum(vk ** 2)) > 1e-10:
                        diag_u = np.sum(Ww * (vk[None, :] ** 2), axis=1) + lam_u_w_eff * 2.0
                        H_u = np.diag(diag_u) + cfg.lam_x_w * P_x
                        u_new = cho_solve(cho_factor(H_u), np.sum(Ww * vk[None, :] * (Rw_p - UV_m), axis=1))
                        rms = float(np.sqrt(np.mean(u_new ** 2)))
                        if rms > 1e-6:
                            u_new /= rms
                            V_wp[:, k] *= rms
                        U_wp[:, k] = u_new
                    UVwp = UV_m + np.outer(U_wp[:, k], V_wp[:, k])

            # 5. Update WSE-only nuisance pass bias & tilt (alpha_t, beta_t)
            if cfg.use_pass_bias:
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

        # 6. Update IRLS Huber weights (symmetric for WSE, asymmetric for Width!)
        pred_h_all = mu_h[:, None] + U_hs @ V_s.T + (U_hp @ V_hp.T if Kph > 0 else 0.0) + alpha[None, :] + x_norm[:, None] * beta[None, :]
        res_h = np.abs(Zh_obs - pred_h_all) / sig_h
        hw_h = np.where(obs_h, np.where(res_h <= cfg.huber_delta_h, 1.0, cfg.huber_delta_h / np.maximum(res_h, 1e-8)), 0.0)
        Wh = w_base_h * hw_h

        Vw_cur = V_s if cfg.couple_channels else V_sw
        pred_w_all = mu_w[:, None] + U_ws @ Vw_cur.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0)
        signed_res_w = (Zw_raw - pred_w_all) / sig_w
        if cfg.use_asymmetric_width_huber:
            delta_w = np.where(
                (signed_res_w < 0.0) & width_neg_risk,
                cfg.huber_delta_w_neg_dark,
                cfg.huber_delta_w_pos,
            )
        else:
            delta_w = cfg.huber_delta_w_pos
        abs_res_w = np.abs(signed_res_w)
        hw_w = np.where(obs_w, np.where(abs_res_w <= delta_w, 1.0, delta_w / np.maximum(abs_res_w, 1e-8)), 0.0)
        Ww = w_base_w * hw_w

    Vw_cur = V_s if cfg.couple_channels else V_sw
    Zw_fit = mu_w[:, None] + U_ws @ Vw_cur.T + (U_wp @ V_wp.T if Kpw > 0 else 0.0)
    return np.clip(Zw_fit, np.log(5.0), np.log(1e5))
