"""Configuration dataclass for the Asymmetric Joint-WRMC Confluence module."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class JointWRMCModuleConfig:
    # --- Asymmetric Joint-WRMC core hyperparameters ---
    rank_shared: int = 4
    rank_priv_h: int = 1
    rank_priv_w: int = 0                  # 0 keeps width anchored cleanly to WSE's hydrograph basis V_s
    w_coupling_gain: float = 0.0          # one-way WSE -> Width coupling (gain sweep on 121 daily gauges, 2026-12-10)
    use_log_width: bool = True
    use_asymmetric_width_huber: bool = True
    huber_delta_h: float = 2.0
    huber_delta_w_pos: float = 2.0
    huber_delta_w_neg_dark: float = 0.55
    lam_mu_h: float = 1e-4
    lam_mu_w: float = 1e-4
    lam_x_h: float = 8.0
    lam_x_w: float = 0.25
    lam_u_h: float = 0.5
    lam_u_w: float = 1.5
    lam_t_shared: float = 28.0
    lam_t_priv: float = 45.0
    lam_v_shared: float = 0.2
    lam_v_priv: float = 1.5
    pass_bias_sigma: float = 0.04
    pass_tilt_sigma: float = 0.03
    use_pass_bias: bool = True
    apply_monotonic_wse: bool = True
    guard_monotonic: bool = True
    lam_curv_mono: float = 0.03
    n_irls: int = 7
    n_als_per_irls: int = 2

    # --- Basin-to-corridor partitioning ---
    max_corridor_len: int = 64
    corridor_overlap: int = 8

    # --- Gross blunder & ice handling ---
    gross_blunder_m: float = 50.0
    ice_clim_max: int = 1                 # ice_clim_f > 1 masked as fill (do not estimate during ice)
    ice_dyn_max: int = 0                  # ice_dyn_f >= 1 masked as fill (do not estimate during ice)
    mask_ice_as_fill: bool = True

    # --- Optional prediagnostics-style hard pre-filters (all off by default) ---
    # An observation failing an enabled filter is excluded from the fit; whether its timestamp is still
    # written (re-estimated from the corridor model) is controlled by output_policy.
    prefilter_reach_q_b: bool = False     # reach_q_b & target_bit_reach != 0
    prefilter_reach_q_max: Optional[int] = None  # if set (e.g. 2), exclude reach_q > prefilter_reach_q_max
    prefilter_xtrk: bool = False          # |xtrk_dist| outside [cross_track_dist_min_m, cross_track_dist_max_m]
    prefilter_dark: bool = False          # dark_frac > dark_max
    prefilter_obs_frac: bool = False      # obs_frac_n <= obs_frac_min
    prefilter_xovr: bool = False          # xovr_cal_q > xover_cal_q_max
    exclude_narrow_reaches: bool = False  # SWORD width < prior_reach_width_min_m: dropped from fit, written as fill
    exclude_short_reaches: bool = False   # SWORD reach length < reach_length_min_m: dropped from fit, written as fill

    # Which timestamps of <rid>_SWOT.nc receive values (all others are written as fill):
    #   "all"      every non-ice timestamp in the file, including passes with no SWOT value at all
    #   "observed" timestamps where the raw file had a WSE or width value (flagged or not)
    #   "valid"    timestamps whose observation passed the enabled pre-filters and the gross-blunder screen
    output_policy: str = "all"
    # Reaches with fewer usable WSE observations (open water, passing pre-filters and the gross-blunder screen)
    # are written as fill instead of being reconstructed from neighbours / the SWORD prior alone.
    min_usable_obs: int = 5

    # --- Reach slope source (written to reach slope and slope2) ---
    #   "corridor" finite differences of the denoised reach WSE between neighbouring reaches (~2 reach lengths);
    #              SWOT's own slope, smoothed in time, where fewer than two reaches of the dam-free run are observed
    #   "measured" SWOT's own slope / slope2 kept wherever measured (not ice, not a gross WSE blunder, |s| <= max);
    #              other written timestamps get a robust temporal smoother of the measured slope
    #   "node"     joint_wrmc run on the reach's node WSE (nodes x days, SWORD node distances), then a linear fit
    #              along the denoised node profile at each timestamp (how SWOT derives slope, after denoising)
    slope_source: str = "corridor"
    node_lam_t_shared: Optional[float] = None   # node-level temporal smoothing; None -> lam_t_shared
    node_lam_t_priv: Optional[float] = None     # None -> lam_t_priv
    node_use_pass_bias: bool = False            # a per-pass tilt would absorb exactly the slope signal
    node_min_nodes: int = 5                     # fewer usable nodes -> fall back to the corridor slope

    gap_diagnostics: bool = False

    # --- Downstream SWOT NetCDF updates ---
    update_wse: bool = True
    update_width: bool = True
    update_slope: bool = True
    update_slope2: bool = True
    update_dxa: bool = True
    update_nodes: bool = True
    # Node update mode:
    #   "pass_bias" (default) keep QC-passing raw SWOT nodes with corridor wse_pass_bias removed
    #               and intra-reach/whole-pass outlier screening (no reach-minus-raw shift).
    #   "wrmc"      Hierarchical Corridor -> Node Joint-WRMC: fit denoised node WSE and log(Width)
    #               anchored to the corridor's temporal hydrograph basis V_s(t) + regularized local
    #               intra-reach mode, with soft quality-flag uncertainties, asymmetric dark-water
    #               width Huber IRLS, guarded smooth downhill monotonicity, and z_bed low-flow guard.
    node_method: str = "pass_bias"
    node_output_policy: str = "reach"      # "reach" (valid reach days passing clean-node gate) | "observed"
    node_rank_basis: int = 3               # max corridor basis cols used for soft prior initialization
    node_rank_local: int = 1               # number of higher intra-reach slope/backwater modes (total modes = 1 + node_rank_local)
    node_lam_v_prior: float = 0.8          # soft corridor prior weight on V_node[:, 0] (in clean-node equivalents)
    node_lam_t: float = 0.25               # light temporal smoothness on V_node[:, 0] (preserves peaks & dry_area/wet_area)
    node_lam_t_higher: float = 4.0         # temporal smoothness on higher intra-reach modes k >= 1
    node_lam_v_higher: float = 2.0         # ridge penalty on higher intra-reach modes k >= 1
    node_gross_blunder_m: float = 15.0     # per-node gross WSE blunder screen vs node median / SWORD p_wse
    node_huber_delta_h: float = 2.5        # gentle symmetric Huber threshold on node WSE (avoids clipping flood/low-flow peaks)
    node_min_obs_per_node: int = 5         # blank individual nodes with fewer usable open-water WSE obs
    node_static_outlier_m: float = 2.5     # drop nodes whose static mu_h jumps > threshold off local + linear reach profile
    node_min_clean_frac_per_pass: float = 0.15  # require >= max(3, frac * n_supported) clean nodes to emit /node/* on a pass
    node_apply_monotonic_wse: bool = True  # guarded anomaly-curvature downhill monotonicity along nodes
    node_lam_curv_mono: float = 0.05       # curvature weight in node ADMM+PAVA monotonic projection
    node_min_mono_slope: float = 2e-6      # strict minimum downhill slope (m/m) to prevent exact-zero PAVA plateaus in BUSBOI
    node_zbed_guard: bool = True           # prevent unobserved/extrapolated days from depressing min_t(node/wse)
    node_busboi_compat: bool = True        # avoid Confluence 4.0.0 BUSBOI Hobs[,-integer(0)] bug when 0 passes have <10 nodes
    node_feedback_to_reach: bool = True    # Stage-3: feed clean Stage-2 node-aggregated WSE/width back to /reach/* & corridor slopes
    node_lam_x_h: float = 4.0              # along-node curvature smoothness on node WSE loadings U_h
    node_lam_x_w: float = 0.20             # lighter along-node smoothness on node log(Width) loadings U_w
    node_lam_u_h: float = 1.5              # shrinkage of U_h toward reach hydrograph prior
    node_lam_u_w: float = 0.60             # lighter shrinkage of U_w (reduces width amplitude compression)
    node_lam_t_local: float = 10.0         # temporal smoothness on rank-1 local intra-reach mode
    node_lam_v_local: float = 4.0          # ridge penalty on rank-1 local intra-reach mode
    node_n_irls: int = 6
    node_n_als_per_irls: int = 2
    node_prefilter_q_max: int = 2         # Stage-2 physical KaRIn fit screen: exclude node_q > threshold
    node_prefilter_q_b: bool = False      # Stage-2 fit screen: exclude node_q_b & target_bit_node != 0
    node_prefilter_xovr: bool = False     # Stage-2 fit screen: exclude node_xovr_cal_q > xover_cal_q_max
    node_prefilter_dark_max: float = 0.75 # Stage-2 fit screen: exclude node_dark_frac > threshold
    node_prefilter_min_pix: int = 5       # Stage-2 fit screen: exclude node_n_good_pix < threshold
    node_apply_quality_flags: bool = True
    node_outlier_m: float = 2.0
    min_slope_m_per_m: float = 1e-6
    max_slope_m_per_m: float = 0.05

    # --- Standard prediagnostics compatibility thresholds (recorded in diagnostics NC + node QC) ---
    prior_reach_width_min_m: float = 60.0
    prior_node_width_min_m: float = 70.0
    reach_length_min_m: float = 5000.0
    cross_track_dist_min_m: float = 10000.0
    cross_track_dist_max_m: float = 60000.0
    dark_max: float = 0.6
    obs_frac_min: float = 0.4
    xover_cal_q_max: int = 1
    target_bit_reach: int = 507510784
    target_bit_node: int = 532680192
    n_node_pix_min: int = 10

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_coupling_gain) or self.w_coupling_gain < 0:
            raise ValueError("w_coupling_gain must be finite and nonnegative")
        if self.max_corridor_len < 1 or self.corridor_overlap < 0:
            raise ValueError("Invalid corridor length or overlap")
        if min(self.n_irls, self.n_als_per_irls, self.node_n_irls, self.node_n_als_per_irls) < 1:
            raise ValueError("Iteration counts must be positive")
        if self.output_policy not in {"all", "observed", "valid"}:
            raise ValueError(f"output_policy must be 'all', 'observed' or 'valid', got {self.output_policy!r}")
        if self.slope_source not in {"corridor", "measured", "node"}:
            raise ValueError(f"slope_source must be 'corridor', 'measured' or 'node', got {self.slope_source!r}")
        if self.node_method not in {"pass_bias", "wrmc"}:
            raise ValueError(f"node_method must be 'pass_bias' or 'wrmc', got {self.node_method!r}")
        if self.node_output_policy not in {"reach", "observed"}:
            raise ValueError(f"node_output_policy must be 'reach' or 'observed', got {self.node_output_policy!r}")

    @classmethod
    def strict(cls) -> "JointWRMCModuleConfig":
        """The Confluence CLI profile, including hierarchical node feedback."""
        return cls.from_file(Path(__file__).with_name("strict.yml"))

    @classmethod
    def from_file(cls, path: str | Path, *, base: JointWRMCModuleConfig | None = None) -> "JointWRMCModuleConfig":
        p = Path(path)
        text = p.read_text()
        if p.suffix.lower() in {".yml", ".yaml"}:
            import yaml

            raw = yaml.safe_load(text)
            if raw is None:
                raw = {}
        elif p.suffix.lower() == ".json":
            raw = json.loads(text)
        else:
            raise ValueError(f"Unsupported config format: {p}")
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must contain a mapping: {p}")
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = set(raw.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config keys in {p}: {sorted(unknown)}")
        return cls(**(base.to_dict() | raw)) if base is not None else cls(**raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
