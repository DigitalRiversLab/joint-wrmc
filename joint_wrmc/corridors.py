"""Partition a Confluence basin.json entry into contiguous SWORD river corridors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import netCDF4 as nc
import numpy as np


@dataclass
class SwordReachMeta:
    reach_id: int
    dist_out_km: float
    reach_len_km: float
    p_wse: float
    p_width: float
    p_slope: float           # m/m
    facc: float
    obstr_type: int
    lakeflag: int
    reach_type: int
    low_slope_flag: int
    n_chan_mod: int
    up_ids: List[int]
    dn_ids: List[int]


def _orient_neighbor_array(arr: np.ndarray, n_reaches: int) -> np.ndarray:
    """Normalize SWORD rch_id_up / rch_id_dn array to shape (n_reaches, 4)."""
    a = np.asarray(arr)
    if a.ndim == 1:
        return a[:, None]
    if a.shape[0] == n_reaches:
        return a
    if a.shape[1] == n_reaches:
        return a.T
    raise ValueError(f"Unexpected neighbor array shape {a.shape} for n_reaches={n_reaches}")


def load_sword_basin_meta(sword_nc: str | Path, reach_ids: Sequence[int]) -> Dict[int, SwordReachMeta]:
    """Load SWORD /reaches static attributes and topology for the requested reach_ids."""
    wanted = {int(r) for r in reach_ids}
    meta: Dict[int, SwordReachMeta] = {}

    with nc.Dataset(str(sword_nc), "r") as ds:
        rg = ds.groups["reaches"]
        all_rids = np.asarray(rg.variables["reach_id"][:], dtype=np.int64)
        n_total = len(all_rids)
        idx_map = {int(r): i for i, r in enumerate(all_rids) if int(r) in wanted}
        if not idx_map:
            return meta

        sel_idx = np.array(sorted(idx_map.values()), dtype=np.int64)

        def _get_1d(name: str, default: float) -> np.ndarray:
            if name not in rg.variables:
                return np.full(len(sel_idx), default, dtype=np.float64)
            v = np.ma.filled(rg.variables[name][sel_idx], default)
            return np.asarray(v, dtype=np.float64)

        rids_s = all_rids[sel_idx]
        dist_out = _get_1d("dist_out", 0.0) / 1000.0
        rch_len = np.clip(_get_1d("reach_length", 10000.0) / 1000.0, 0.1, 200.0)
        p_wse = _get_1d("wse", np.nan)
        p_width = np.clip(_get_1d("width", 100.0), 5.0, 50000.0)
        # SWORD slope is in m/km -> convert to m/m
        p_slope = np.clip(_get_1d("slope", 0.1) / 1000.0, 1e-6, 0.05)
        facc = np.clip(_get_1d("facc", 100.0), 1.0, 1e9)
        obstr = np.rint(_get_1d("obstr_type", 0.0)).astype(np.int32)
        lake = np.rint(_get_1d("lakeflag", 0.0)).astype(np.int32)
        low_slp = np.rint(_get_1d("low_slope_flag", 0.0)).astype(np.int32)
        n_chan = np.rint(_get_1d("n_chan_mod", 1.0)).astype(np.int32)
        # Reach type is the last digit of the 11-digit SWORD reach_id (1=river, 3=lake-on-river, 4=dam, 5=unreliable, 6=ghost)
        rch_type = (rids_s % 10).astype(np.int32)

        up_full = _orient_neighbor_array(np.ma.filled(rg.variables["rch_id_up"][:], 0), n_total)
        dn_full = _orient_neighbor_array(np.ma.filled(rg.variables["rch_id_dn"][:], 0), n_total)
        up_sel = up_full[sel_idx].astype(np.int64)
        dn_sel = dn_full[sel_idx].astype(np.int64)

        for k, rid in enumerate(rids_s):
            u_list = [int(x) for x in up_sel[k] if int(x) > 0 and int(x) in wanted and int(x) != int(rid)]
            d_list = [int(x) for x in dn_sel[k] if int(x) > 0 and int(x) in wanted and int(x) != int(rid)]
            meta[int(rid)] = SwordReachMeta(
                reach_id=int(rid),
                dist_out_km=float(dist_out[k]),
                reach_len_km=float(rch_len[k]),
                p_wse=float(p_wse[k]),
                p_width=float(p_width[k]),
                p_slope=float(p_slope[k]),
                facc=float(facc[k]),
                obstr_type=int(obstr[k]),
                lakeflag=int(lake[k]),
                reach_type=int(rch_type[k]),
                low_slope_flag=int(low_slp[k]),
                n_chan_mod=int(n_chan[k]),
                up_ids=u_list,
                dn_ids=d_list,
            )

    return meta


def partition_basin_into_corridors(
    meta: Dict[int, SwordReachMeta],
    available_rids: Sequence[int],
) -> List[List[int]]:
    """Decompose available reaches into disjoint contiguous upstream->downstream corridors.

    Strategy:
      1. Consider the induced directed graph over `available_rids` using SWORD `dn_ids` / `up_ids`.
      2. Starting from headwaters / longest-facc stems (highest `dist_out_km`, then largest `facc`),
         trace maximal downstream chains picking the largest-`facc` unvisited downstream neighbor
         (and preferring mainstem continuations where upstream/downstream `facc` match smoothly).
      3. Every reach in `available_rids` appears in exactly one corridor, ordered upstream -> downstream.
    """
    avail_set = {int(r) for r in available_rids if int(r) in meta}
    # Add any reaches missing from SWORD as singletons at the end
    missing = [int(r) for r in available_rids if int(r) not in meta]

    # Build in-degree within avail_set
    in_deg = {r: 0 for r in avail_set}
    for r in avail_set:
        for dn in meta[r].dn_ids:
            if dn in avail_set:
                in_deg[dn] += 1

    visited: set[int] = set()
    corridors: List[List[int]] = []

    def _trace_from(start: int) -> List[int]:
        chain = [start]
        visited.add(start)
        cur = start
        while True:
            cands = [dn for dn in meta[cur].dn_ids if dn in avail_set and dn not in visited]
            if not cands:
                break
            # Prefer largest facc continuation (mainstem), breaking ties by smaller dist_out drop
            cands.sort(key=lambda r: (-meta[r].facc, abs(meta[cur].dist_out_km - meta[r].dist_out_km)))
            nxt = cands[0]
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        return chain

    # Pass 1: start from true headwaters (in_deg == 0), ordered by largest downstream reach potential
    # (highest dist_out_km first so longest mainstems claim the trunk!)
    headwaters = sorted(
        [r for r in avail_set if in_deg[r] == 0],
        key=lambda r: (-meta[r].dist_out_km, -meta[r].facc),
    )
    for hw in headwaters:
        if hw not in visited:
            corridors.append(_trace_from(hw))

    # Pass 2: any remaining nodes (e.g., cycles in braided deltas) ordered by dist_out descending
    remaining = sorted(
        [r for r in avail_set if r not in visited],
        key=lambda r: (-meta[r].dist_out_km, -meta[r].facc),
    )
    for r in remaining:
        if r not in visited:
            corridors.append(_trace_from(r))

    # Pass 3: try prepending/merging tiny tributary fragments? Keep exact disjoint chains;
    # ensure monotonic ordering by dist_out_km is preserved along each chain.
    for r in missing:
        corridors.append([r])

    return corridors


def chunk_long_corridor(
    corridor: List[int],
    max_len: int = 64,
    overlap: int = 8,
) -> List[Tuple[int, int]]:
    """Return list of (start, end) slices covering `corridor` with `overlap` reaches."""
    n = len(corridor)
    if n <= max_len:
        return [(0, n)]
    ov = min(overlap, max_len // 3)
    step = max(1, max_len - ov)
    slices: List[Tuple[int, int]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + max_len)
        slices.append((pos, end))
        if end >= n:
            break
        pos += step
    return slices
