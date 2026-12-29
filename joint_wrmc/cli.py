"""Confluence CLI entry point for Asymmetric Joint-WRMC (drop-in replacement for prediagnostics).

Runs at basin scale (1 task = 1 entry of input/basin.json):
  python3 /app/run_joint_wrmc.py -j basin.json -i 0
  python3 /app/run_joint_wrmc.py -j basin.json -i 0-4 --w-coupling-gain 0.0
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path

from . import __version__
from .config import JointWRMCModuleConfig
from .pipeline import load_basin_entries, process_basin


def _parse_indices(idx_str: str, n_entries: int) -> range:
    s = str(idx_str).strip()
    if s == "-256":
        if "AWS_BATCH_JOB_ARRAY_INDEX" not in os.environ:
            raise ValueError("-i -256 requires AWS_BATCH_JOB_ARRAY_INDEX")
        s = os.environ["AWS_BATCH_JOB_ARRAY_INDEX"]
    if "-" in s and not s.startswith("-"):
        lo_s, hi_s = s.split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
    else:
        lo = hi = int(s)
    if lo < 0 or lo >= n_entries:
        raise IndexError(f"Index {lo} out of range for basin list of length {n_entries}")
    if hi < lo:
        raise ValueError("Index range must be ascending")
    hi = min(hi, n_entries - 1)
    return range(lo, hi + 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Asymmetric Joint-WRMC Confluence module")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--profile", choices=("strict", "legacy"), default="strict",
                    help="Base settings before config overrides (default: strict with node feedback)")
    ap.add_argument("--gap-diagnostics", action="store_true",
                    help="Compute separate experimental gap estimates and 90%% bounds in diagnostics")
    ap.add_argument("-j", "--basin-json", default="basin.json", help="Basin index JSON inside input_dir")
    ap.add_argument("-i", "--index", default=os.environ.get("AWS_BATCH_JOB_ARRAY_INDEX", "0"),
                    help="0-based index or start-end range into basin.json (-256 reads AWS_BATCH_JOB_ARRAY_INDEX)")
    ap.add_argument("--input-dir", default="/mnt/data/input", help="Confluence input mount directory")
    ap.add_argument("--output-dir", default="/mnt/data/output", help="Confluence diagnostics/prediagnostics output dir")
    ap.add_argument("--config", default=None, help="Optional YAML/JSON config file overriding defaults")
    ap.add_argument("--w-coupling-gain", type=float, default=None, help="Override asymmetric width coupling gain")
    ap.add_argument("--no-monotonic", action="store_true", help="Disable guarded downhill monotonicity on WSE")
    ap.add_argument("--no-ice-mask", action="store_true", help="Disable masking ice-flagged timestamps as fill")
    ap.add_argument("--dry-run", action="store_true", help="Compute fits without modifying SWOT.nc or writing output")
    args = ap.parse_args()

    cfg = JointWRMCModuleConfig.strict() if args.profile == "strict" else JointWRMCModuleConfig()
    try:
        if args.config:
            cfg = JointWRMCModuleConfig.from_file(args.config, base=cfg)
        cfg = replace(
            cfg,
            w_coupling_gain=cfg.w_coupling_gain if args.w_coupling_gain is None else args.w_coupling_gain,
            apply_monotonic_wse=cfg.apply_monotonic_wse and not args.no_monotonic,
            mask_ice_as_fill=cfg.mask_ice_as_fill and not args.no_ice_mask,
            gap_diagnostics=cfg.gap_diagnostics or args.gap_diagnostics,
        )
    except (OSError, ValueError, TypeError) as exc:
        ap.error(str(exc))

    input_dir = Path(args.input_dir)
    basin_json = Path(args.basin_json)
    if not basin_json.is_absolute():
        basin_json = input_dir / basin_json

    try:
        entries = load_basin_entries(basin_json)
        indices = _parse_indices(args.index, len(entries))
    except (OSError, ValueError, IndexError) as exc:
        ap.error(str(exc))

    failed = 0
    for idx in indices:
        entry = entries[idx]
        bid = entry.get("basin_id", str(idx))
        try:
            stats = process_basin(entry, input_dir, args.output_dir, cfg, dry_run=args.dry_run)
            print(
                f"basin {idx} ({stats['basin_id']}): processed {stats['n_processed']}/{stats['n_requested']} "
                f"reaches across {stats['n_corridors']} corridors, excluded={stats.get('n_excluded', 0)}, insufficient={stats.get('n_insufficient', 0)}, node_slope={stats.get('n_node_slope', 0)} "
                f"node_feedback={stats.get('n_node_feedback', 0)} (missing_swot={stats['n_missing_swot']}) in {stats['runtime_s']:.2f}s",
                flush=True,
            )
        except Exception:
            failed += 1
            print(f"basin {idx} ({bid}) FAILED:\n{traceback.format_exc()}", flush=True)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
