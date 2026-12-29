"""Create a small synthetic Confluence mount for tests or container checks."""

import json
from pathlib import Path

import netCDF4 as nc
import numpy as np

from joint_wrmc.io_nc import FLOAT_FILL, INT_FILL

# Reach-specific gross WSE blunders as (reach_idx, t). Kept off the dark-water (t=10), gap (t=12) and ice
# (t=20, 21) timestamps. Blunders are deliberately NOT corridor-wide: a +3.5 m jump on every reach in the same
# pass is indistinguishable from a real flood pulse for a spatio-temporal low-rank model, and the solver
# (correctly) keeps it as signal.
BLUNDER_CELLS = [(0, 5), (3, 8), (6, 15), (9, 27), (11, 33), (4, 36)]
BLUNDER_M = 3.5

# Synthetic node geometry: the node WSE profile drops NODE_DROP_M over NODE_SPAN_M -> TRUE_SLOPE, with
# independent per-node noise (the reach-level slope2 noise is 4e-5).
NODES_PER_REACH = 5
NODE_SPAN_M = 5333.3
NODE_DROP_M = 0.8
TRUE_SLOPE = NODE_DROP_M / NODE_SPAN_M
NODE_NOISE_M = 0.15


def _node_id(rid: int, k: int) -> int:
    return int(rid) * 1000 + 10 * (k + 1) + 1


def make_synthetic_basin(tmp_path: Path, n_reaches: int = 12, nt: int = 40, with_ice: bool = True, with_blunders: bool = True):
    """Create a complete synthetic Confluence basin (basin.json, sword.nc, <rid>_SWOT.nc)."""
    in_dir = tmp_path / "input"
    swot_dir = in_dir / "swot"
    sword_dir = in_dir / "sword"
    out_dir = tmp_path / "output"
    swot_dir.mkdir(parents=True)
    sword_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    rng = np.random.default_rng(1234)
    rids = [74210000001 + 10 * i for i in range(n_reaches)]
    dist_out = np.array([(n_reaches - i) * 10000.0 for i in range(n_reaches)], dtype=np.float64)
    p_wse = 100.0 - 1.5 * np.arange(n_reaches, dtype=np.float64)
    p_width = 150.0 + 15.0 * np.arange(n_reaches, dtype=np.float64)
    p_slope_m_km = np.full(n_reaches, 0.15, dtype=np.float64)

    # Write synthetic SWORD NetCDF
    sword_path = sword_dir / "na_sword_v17.nc"
    with nc.Dataset(str(sword_path), "w") as ds:
        rg = ds.createGroup("reaches")
        rg.createDimension("num_reaches", n_reaches)
        rg.createDimension("num_domains", 4)
        rg.createVariable("reach_id", "i8", ("num_reaches",))[:] = rids
        rg.createVariable("dist_out", "f8", ("num_reaches",))[:] = dist_out
        rg.createVariable("reach_length", "f8", ("num_reaches",))[:] = np.full(n_reaches, 10000.0)
        rg.createVariable("wse", "f8", ("num_reaches",))[:] = p_wse
        rg.createVariable("width", "f8", ("num_reaches",))[:] = p_width
        rg.createVariable("slope", "f8", ("num_reaches",))[:] = p_slope_m_km
        rg.createVariable("facc", "f8", ("num_reaches",))[:] = 1000.0 + 200.0 * np.arange(n_reaches)
        rg.createVariable("obstr_type", "i4", ("num_reaches",))[:] = np.zeros(n_reaches, dtype=np.int32)
        rg.createVariable("lakeflag", "i4", ("num_reaches",))[:] = np.zeros(n_reaches, dtype=np.int32)
        rg.createVariable("low_slope_flag", "i4", ("num_reaches",))[:] = np.zeros(n_reaches, dtype=np.int32)
        rg.createVariable("n_chan_mod", "i4", ("num_reaches",))[:] = np.ones(n_reaches, dtype=np.int32)

        up = np.zeros((4, n_reaches), dtype=np.int64)
        dn = np.zeros((4, n_reaches), dtype=np.int64)
        for i in range(n_reaches):
            if i > 0:
                up[0, i] = rids[i - 1]
            if i < n_reaches - 1:
                dn[0, i] = rids[i + 1]
        rg.createVariable("rch_id_up", "i8", ("num_domains", "num_reaches"))[:] = up
        rg.createVariable("rch_id_dn", "i8", ("num_domains", "num_reaches"))[:] = dn

        # SWORD nodes: NODES_PER_REACH per reach spanning NODE_SPAN_M, so the node profile slope is TRUE_SLOPE
        ndg = ds.createGroup("nodes")
        nn = n_reaches * NODES_PER_REACH
        ndg.createDimension("num_nodes", nn)
        node_off = np.linspace(NODE_SPAN_M / 2, -NODE_SPAN_M / 2, NODES_PER_REACH)
        ndg.createVariable("node_id", "i8", ("num_nodes",))[:] = [_node_id(r, k) for r in rids for k in range(NODES_PER_REACH)]
        ndg.createVariable("reach_id", "i8", ("num_nodes",))[:] = np.repeat(rids, NODES_PER_REACH)
        ndg.createVariable("dist_out", "f8", ("num_nodes",))[:] = (dist_out[:, None] + node_off[None, :]).ravel()
        ndg.createVariable("node_length", "f8", ("num_nodes",))[:] = np.full(nn, NODE_SPAN_M / (NODES_PER_REACH - 1))
        ndg.createVariable("wse", "f8", ("num_nodes",))[:] = (p_wse[:, None] + NODE_DROP_M * np.linspace(0.5, -0.5, NODES_PER_REACH)[None, :]).ravel()
        ndg.createVariable("width", "f8", ("num_nodes",))[:] = np.repeat(p_width, NODES_PER_REACH)

    # True smooth hydrograph
    t_days = np.arange(nt, dtype=np.float64) * 10.0
    t_sec = 741484800.0 + t_days * 86400.0
    hydro = 1.8 * np.sin(2.0 * np.pi * t_days / 365.25) + 0.6 * np.cos(4.0 * np.pi * t_days / 365.25)
    WSE_true = p_wse[:, None] + (0.8 + 0.04 * np.arange(n_reaches))[:, None] * hydro[None, :]
    W_true = p_width[:, None] * np.exp(0.12 * hydro[None, :])

    nx_nodes = NODES_PER_REACH
    rng_nodes = np.random.default_rng(99)  # separate stream: keeps the reach-level draws unchanged
    for i, rid in enumerate(rids):
        wse_obs = WSE_true[i] + rng.normal(0.0, 0.12, size=nt)
        w_obs = W_true[i] * np.exp(rng.normal(0.0, 0.05, size=nt))
        dark = rng.uniform(0.0, 0.15, size=nt)
        obs_fn = np.ones(nt, dtype=np.float64)
        ice_c = np.zeros(nt, dtype=np.int32)
        ice_d = np.zeros(nt, dtype=np.int32)
        rq = np.zeros(nt, dtype=np.int32)
        xovr = np.zeros(nt, dtype=np.int32)

        if with_blunders and nt >= 15:
            # Inject reach-specific 3.5 m gross WSE blunders and a -65% dark-water width drop at t=10
            for bi, bt in BLUNDER_CELLS:
                if bi == i and bt < nt:
                    wse_obs[bt] += BLUNDER_M
            w_obs[10] *= 0.35
            dark[10] = 0.75
            # Inject missing value at t=12
            wse_obs[12] = FLOAT_FILL
            w_obs[12] = FLOAT_FILL

        if with_ice and nt >= 25:
            ice_c[20] = 2  # climatological ice > 1
            ice_d[21] = 1  # dynamic ice >= 1

        sw_path = swot_dir / f"{rid}_SWOT.nc"
        with nc.Dataset(str(sw_path), "w") as ds:
            ds.createDimension("nt", nt)
            ds.createDimension("nx", nx_nodes)
            rg = ds.createGroup("reach")
            rg.createDimension("chartime", 20)
            rg.createVariable("reach_id", "i8", ())[:] = rid
            rg.createVariable("time", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = t_sec
            ts_arr = np.full((nt, 20), b" ", dtype="|S1")
            for k in range(nt):
                s = f"2024-01-{(k % 28) + 1:02d}T00:00:00Z".encode("ascii")[:20]
                ts_arr[k, : len(s)] = np.frombuffer(s, dtype="S1")
            rg.createVariable("time_str", "|S1", ("nt", "chartime"))[:] = ts_arr
            rg.createVariable("wse", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = wse_obs
            rg.createVariable("wse_u", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, 0.12)
            rg.createVariable("width", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = w_obs
            rg.createVariable("p_width", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, p_width[i])
            rg.createVariable("p_length", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, 10000.0)
            rg.createVariable("slope", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, 1.5e-4) + rng.normal(0, 5e-5, nt)
            rg.createVariable("slope2", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, 1.5e-4) + rng.normal(0, 4e-5, nt)
            rg.createVariable("d_x_area", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = (WSE_true[i] - p_wse[i]) * p_width[i]
            rg.createVariable("reach_q", "i4", ("nt",), fill_value=INT_FILL)[:] = rq
            rg.createVariable("reach_q_b", "i4", ("nt",), fill_value=INT_FILL)[:] = np.zeros(nt, dtype=np.int32)
            rg.createVariable("dark_frac", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = dark
            rg.createVariable("ice_clim_f", "i4", ("nt",), fill_value=INT_FILL)[:] = ice_c
            rg.createVariable("ice_dyn_f", "i4", ("nt",), fill_value=INT_FILL)[:] = ice_d
            rg.createVariable("obs_frac_n", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = obs_fn
            rg.createVariable("xovr_cal_q", "i4", ("nt",), fill_value=INT_FILL)[:] = xovr
            rg.createVariable("xtrk_dist", "f8", ("nt",), fill_value=FLOAT_FILL)[:] = np.full(nt, 30000.0)

            ng = ds.createGroup("node")
            ng.createVariable("reach_id", "i8", ())[:] = rid
            ng.createVariable("node_id", "i8", ("nx",))[:] = [_node_id(rid, k) for k in range(nx_nodes)]
            node_wse = (wse_obs[None, :] + NODE_DROP_M * np.linspace(0.5, -0.5, nx_nodes)[:, None]
                        + rng_nodes.normal(0.0, NODE_NOISE_M, size=(nx_nodes, nt)))
            ng.createVariable("wse", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.where(wse_obs[None, :] == FLOAT_FILL, FLOAT_FILL, node_wse)
            ng.createVariable("wse_u", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.full((nx_nodes, nt), NODE_NOISE_M)
            ng.createVariable("width", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.broadcast_to(w_obs[None, :], (nx_nodes, nt))
            ng.createVariable("slope", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.full((nx_nodes, nt), 1.5e-4)
            ng.createVariable("slope2", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.full((nx_nodes, nt), 1.5e-4)
            ng.createVariable("d_x_area", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.broadcast_to(((WSE_true[i] - p_wse[i]) * p_width[i])[None, :], (nx_nodes, nt))
            ng.createVariable("node_q_b", "i4", ("nx", "nt"), fill_value=INT_FILL)[:] = np.zeros((nx_nodes, nt), dtype=np.int32)
            ng.createVariable("dark_frac", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.broadcast_to(dark[None, :], (nx_nodes, nt))
            ng.createVariable("ice_clim_f", "i4", ("nx", "nt"), fill_value=INT_FILL)[:] = np.broadcast_to(ice_c[None, :], (nx_nodes, nt))
            ng.createVariable("ice_dyn_f", "i4", ("nx", "nt"), fill_value=INT_FILL)[:] = np.broadcast_to(ice_d[None, :], (nx_nodes, nt))
            ng.createVariable("xovr_cal_q", "i4", ("nx", "nt"), fill_value=INT_FILL)[:] = np.zeros((nx_nodes, nt), dtype=np.int32)
            ng.createVariable("xtrk_dist", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.full((nx_nodes, nt), 30000.0)
            ng.createVariable("p_width", "f8", ("nx", "nt"), fill_value=FLOAT_FILL)[:] = np.full((nx_nodes, nt), p_width[i])
            ng.createVariable("n_good_pix", "i4", ("nx", "nt"), fill_value=INT_FILL)[:] = np.full((nx_nodes, nt), 25, dtype=np.int32)

    entry = {"basin_id": "7421", "reach_id": rids, "sword": "na_sword_v17.nc", "sos": "na_sword_v17_SOS_priors.nc"}
    (in_dir / "basin.json").write_text(json.dumps([entry], indent=2))
    return in_dir, out_dir, entry, WSE_true, W_true


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for the demonstration mount")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    make_synthetic_basin(args.directory)
