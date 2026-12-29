"""Experimental gap-only estimates and nominal 90% RiverSP prediction intervals."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._gap_fits import fit_height, fit_log_width
from .solver import CorridorArrays, effective_wse_sigma

GAP_FIELDS = ("wse", "wse_lo", "wse_hi", "width", "width_lo", "width_hi")


@lru_cache(maxsize=1)
def _models():
    return json.loads(Path(__file__).with_name("gap_models.json").read_text())


def adaptive_log_width(joint, independent, observed, reach_q, dark_frac, obs_frac_n):
    """Blend predictions in log space using only retained, reliable width support.

    For a missing width, borrow mostly from the independent spatial fit if
    several high-quality widths remain on that day. Keep the joint fit on
    observed cells and when the pass is entirely missing.
    """
    reliable = (
        observed
        & (reach_q >= 0)
        & (reach_q <= 1)
        & (~np.isfinite(dark_frac) | (dark_frac <= 0.25))
        & (~np.isfinite(obs_frac_n) | (obs_frac_n >= 0.75))
    )
    n = reliable.sum(axis=0)
    weight = np.where(observed, 0.0, n / (n + 3.0))
    return joint + weight * (independent - joint)


def interval_features(data, values, observed, prediction, target, floor=0.05):
    """Features at target locations. No target observations or target flags are read."""
    i, j = np.where(target)
    n = observed.sum(axis=1)
    nt = observed.sum(axis=0)
    residual = np.abs(values[observed] - prediction[observed])
    global_scale = max(np.median(residual), floor) if residual.size else floor
    loc = np.empty((len(n), 3))
    for k, row in enumerate(observed):
        v = values[k, row]
        err = abs(v - prediction[k, row])
        if v.size >= 5:
            loc[k, :2] = np.quantile(err, [0.5, 0.9])
            loc[k, 2] = np.median(abs(np.diff(v)))
        else:
            loc[k] = global_scale
    days = data.t_days
    x = data.dist_out_km
    spatial = np.zeros(len(i))
    temporal = np.zeros(len(i))
    for t in np.unique(j):
        idx = j == t
        if nt[t]:
            spatial[idx] = np.min(abs(x[i[idx], None] - x[observed[:, t]]), axis=1)
        else:
            temporal[idx] = min(abs(days[t] - days[nt > 0]), default=365.0)
    row_dt = np.zeros(len(i))
    for k in np.unique(i):
        idx = i == k
        row_dt[idx] = np.min(abs(days[j[idx], None] - days[observed[k]]), axis=1) if n[k] else 365.0
    return np.column_stack(
        [
            np.ones(len(i)),
            np.full(len(i), np.log(global_scale)),
            np.log(np.maximum(loc[i], floor)),
            np.log1p(n[i]),
            np.log1p(nt[j]),
            np.log1p(spatial),
            np.log1p(temporal),
            np.log1p(row_dt),
            (nt[j] == 0).astype(float),
            np.log(np.clip(data.p_width[i], 5.0, 1e5)),
        ]
    )


def calibrated_radius(x, model):
    """90% half-width in the fitted variable's units, meters or log-width."""
    return np.exp(x @ np.asarray(model["coefficients"])) * model["scale"]


def bracketed_log_width(data, observed, joint, adaptive):
    """Use spatial blending only for interior gaps of at most six reaches.

    A reliable observation must bracket each end on the same date. Dams
    split the corridor. At exposed swath edges keep the joint prediction.
    """
    reliable = (
        observed
        & (data.reach_q >= 0)
        & (data.reach_q <= 1)
        & (~np.isfinite(data.dark_frac) | (data.dark_frac <= 0.25))
        & (~np.isfinite(data.obs_frac_n) | (data.obs_frac_n >= 0.75))
        & ((data.ice_dyn_f <= 0) | (data.ice_dyn_f >= 10))
    )
    i = np.arange(len(observed))[:, None]
    up = np.maximum.accumulate(np.where(reliable, i, -100), axis=0)
    down = np.minimum.accumulate(np.where(reliable, i, len(i) + 100)[::-1], axis=0)[::-1]
    dam = data.obstr_type > 0
    region = np.cumsum(np.r_[0, (dam[:-1] | dam[1:]).astype(int)])
    supported = (
        (down - up <= 7) & ~observed & (region[np.maximum(up, 0)] == region[np.minimum(down, len(i) - 1)])
    )
    return np.where(supported, adaptive, joint)


def gap_bounds(data, values, observed, prediction, variable, models, target=None):
    """90% bounds for gaps only, in meters for h or log-meters for w.

    Use the pass calibration when a whole date is unobserved. This model
    estimates disagreement with screened RiverSP observations on interior
    gaps. Intervals are undefined on entirely unobserved reaches and beyond
    the first and last corridor dates with measurements.
    """
    if variable not in ("h", "w"):
        raise ValueError("variable must be h or w")
    any_obs = observed.any(axis=0)
    inside = np.maximum.accumulate(any_obs) & np.maximum.accumulate(any_obs[::-1])[::-1]
    missing = ~observed & observed.any(axis=1)[:, None] & inside
    if target is not None:
        missing &= target
    radius = np.full(prediction.shape, np.nan)
    for kind, use in [("spatial", any_obs), ("pass", ~any_obs)]:
        cells = missing & use
        if cells.any():
            x = interval_features(data, values, observed, prediction, cells)
            radius[cells] = calibrated_radius(x, models[variable + "_" + kind])
    return prediction - radius, prediction + radius


def predict_gaps(data: CorridorArrays, ice_mask: np.ndarray, gross_bad_h: np.ndarray) -> dict[str, np.ndarray]:
    """Predict supported open-water gaps in one prefiltered corridor chunk.

    The results are independent of final node feedback. Never expose a point
    estimate without both bounds. The Confluence writer maps these arrays
    back onto each reach's original timestamps.
    """
    h = (data.wse > -1000.0) & (data.wse < 9000.0) & ~ice_mask & ~gross_bad_h
    w = (data.width > 5.0) & (data.width < 1e5) & ~ice_mask
    if not h.any() or not w.any() or (h.all() and w.all()):
        return {name: np.full(data.wse.shape, np.nan) for name in GAP_FIELDS}
    sigma = effective_wse_sigma(data.wse_u, data.reach_q, data.dark_frac, data.xovr_cal_q,
                                data.ice_dyn_f, data.obs_frac_n)
    height = fit_height(data, h, sigma)
    joint = fit_log_width(data, h, w, sigma, coupled=True)
    separate = fit_log_width(data, h, w, sigma, coupled=False)
    blend = adaptive_log_width(joint, separate, w, data.reach_q, data.dark_frac, data.obs_frac_n)
    lw = bracketed_log_width(data, w, joint, blend)
    h_lo, h_hi = gap_bounds(data, data.wse, h, height, "h", _models(), ~ice_mask)
    w_lo, w_hi = gap_bounds(data, np.log(np.maximum(data.width, 5.0)), w, lw, "w", _models(), ~ice_mask)
    return {
        "wse": np.where(np.isfinite(h_lo) & np.isfinite(h_hi), height, np.nan),
        "width": np.where(np.isfinite(w_lo) & np.isfinite(w_hi), np.exp(lw), np.nan),
        "wse_lo": h_lo, "wse_hi": h_hi,
        "width_lo": np.exp(w_lo), "width_hi": np.exp(w_hi),
    }
