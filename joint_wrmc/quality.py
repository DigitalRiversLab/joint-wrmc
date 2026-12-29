"""Analytical WRMC Quality Index on the final reach series."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quality:
    wqi: float = np.nan
    q_corr: float = np.nan
    q_h: float = np.nan
    q_w: float = np.nan
    cor_snr: float = np.nan
    wse_resid_m: float = np.nan
    logw_resid: float = np.nan

    @property
    def label(self) -> str:
        if not np.isfinite(self.wqi):
            return "unknown"
        if self.wqi >= 0.50:
            return "high"
        return "medium" if self.wqi >= 0.30 else "low"


def _median(x):
    finite = np.asarray(x)[np.isfinite(x)]
    return float(np.median(finite)) if finite.size else np.nan


def _mad(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) >= 5 else np.nan


def corridor_quality(staged: list[dict]) -> list[Quality]:
    """Score supported reaches after node feedback and output masking."""
    sigmas = [_median(st["wse_std"]) for st in staged]
    iqrs = []
    for st in staged:
        h = st["wse_new"]
        h = h[np.isfinite(h)]
        iqrs.append(np.subtract(*np.percentile(h, [75, 25])) if h.size >= 5 else np.nan)

    snr = _median(iqrs) / max(_median(sigmas), 0.05)
    q_corr = snr / (snr + 4.0)
    scores = []
    for st, sigma, iqr in zip(staged, sigmas, iqrs):
        if not np.isfinite(iqr) or not np.isfinite(snr):
            scores.append(Quality())
            continue
        rd = st["rd"]
        rh = _mad(rd.wse - st["wse_new"] - np.nan_to_num(st["wse_pb"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            rw = _mad(np.log(rd.width) - np.log(st["width_new"]))
        err_h = rh if np.isfinite(rh) else max(sigma, 0.05)
        err_w = rw if np.isfinite(rw) else _median(st["logw_std"])
        q_h = 1.0 / (1.0 + err_h / 0.25)
        q_w = 1.0 / (1.0 + err_w / 0.15)
        score = np.cbrt(q_corr * q_h * q_w) if np.isfinite(q_w) else np.sqrt(q_corr * q_h)
        scores.append(Quality(score, q_corr, q_h, q_w, snr, rh, rw))
    return scores
