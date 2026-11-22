"""Convert HitPF's CLD files with Pandora columns to key4hep track and cluster records, one cluster per Pandora PFO.

Targets are the file's own particles, assigned to tracks and clusters by assign_genparticles_to_obj_and_merge.

  python3 convert_clusters.py --in pf_tree_10100.parquet --out out/pf_tree_10100.parquet --stats out/pf_tree_10100.json
"""

import argparse
import json
import re
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from mlpf.conf import EDM4HEP
from mlpf.data.target_building import (
    EventData,
    assign_genparticles_to_obj_and_merge,
    map_charged_to_neutral,
    map_neutral_to_charged,
    map_pdgid_to_candid,
)

TRK, CL = EDM4HEP.TrackFeatures.get_names(), EDM4HEP.ClusterFeatures.get_names()
Y = ["PDG", "charge", "pt", "eta", "sin_phi", "cos_phi", "energy", "ispu", "generatorStatus", "simulatorStatus", "gp_to_track",
     "gp_to_cluster", "jet_idx", "particle_number"]  # fmt: skip
# HitPF columns (HitPF_datageneration preprocessing/utils.py)
T_COL = {"elemtype": 0, "pt": 1, "eta": 2, "sin_phi": 3, "cos_phi": 4, "p": 5, "chi2": 15, "ndf": 16, "tanLambda": 17, "D0": 18,
         "omega": 19, "Z0": 20, "time": 21}  # fmt: skip
H_E, H_POS, H_SUB = 5, slice(6, 9), 10  # subdetector: 1 ECAL, 2 HCAL, 3 MUON
G_PDG, G_STATUS, G_CHARGE, G_PT, G_ETA, G_PHI, G_E, G_SIM = 0, 1, 2, 3, 4, 5, 8, 9
P_PDG, P_MOM, P_E = 0, slice(1, 4), 7


def track_features(xt):
    out = np.zeros((len(xt), len(TRK)), np.float32)
    for name, col in T_COL.items():
        out[:, TRK.index(name)] = xt[:, col]
    return out


def cluster_features(xh, cl_of_hit, n_cl):
    """One row per cluster from its hits: energy sums, energy-weighted position and spread."""
    out = np.zeros((n_cl, len(CL)), np.float32)
    k = cl_of_hit >= 0
    c, e, pos, sub = cl_of_hit[k], xh[k, H_E].astype(np.float64), xh[k, H_POS].astype(np.float64), xh[k, H_SUB]
    E = np.bincount(c, e, n_cl)
    w = np.where(E > 0, E, 1.0)
    mean = np.stack([np.bincount(c, e * pos[:, j], n_cl) / w for j in range(3)], 1)
    var = np.stack([np.bincount(c, e * (pos[:, j] - mean[c, j]) ** 2, n_cl) / w for j in range(3)], 1)
    r = np.linalg.norm(mean, axis=1)
    theta = np.arccos(np.divide(mean[:, 2], r, out=np.zeros(n_cl), where=r > 0))
    phi = np.arctan2(mean[:, 1], mean[:, 0])
    cols = {
        "elemtype": 2, "et": E * np.sin(theta), "eta": -np.log(np.tan(np.clip(theta, 1e-6, np.pi - 1e-6) / 2)),
        "sin_phi": np.sin(phi), "cos_phi": np.cos(phi), "energy": E, "position.x": mean[:, 0], "position.y": mean[:, 1],
        "position.z": mean[:, 2], "iTheta": theta, "energy_ecal": np.bincount(c[sub == 1], e[sub == 1], n_cl),
        "energy_hcal": np.bincount(c[sub == 2], e[sub == 2], n_cl), "energy_other": np.bincount(c[sub == 3], e[sub == 3], n_cl),
        "num_hits": np.bincount(c, minlength=n_cl), "sigma_x": np.sqrt(var[:, 0]), "sigma_y": np.sqrt(var[:, 1]),
        "sigma_z": np.sqrt(var[:, 2]), "num_muon_hits": np.bincount(c[sub == 3], minlength=n_cl),
        "energy_muon": np.bincount(c[sub == 3], e[sub == 3], n_cl),
    }  # fmt: skip
    for name, v in cols.items():
        out[:, CL.index(name)] = v
    return out


def targets(xg, xh, yh, yt, cl_of_hit, n_trk, n_cl):
    """(ytarget_track, ytarget_cluster, particles dropped, particles merged) with upstream's assignment and merge."""
    n_gp, e = len(xg), xh[:, H_E].astype(np.float64)
    hk, tk, ck = np.flatnonzero(yh >= 0), np.flatnonzero(yt >= 0), np.flatnonzero(cl_of_hit >= 0)
    e_calo = np.bincount(yh[hk], e[hk], n_gp)
    gen = {
        "PDG": xg[:, G_PDG], "charge": xg[:, G_CHARGE], "pt": xg[:, G_PT], "eta": xg[:, G_ETA], "phi": xg[:, G_PHI],
        "energy": xg[:, G_E], "ispu": np.zeros(n_gp), "generatorStatus": xg[:, G_STATUS], "simulatorStatus": xg[:, G_SIM],
        "gp_to_track": np.bincount(yt[tk], minlength=n_gp).astype(np.float64), "gp_to_cluster": e_calo, "jet_idx": np.zeros(n_gp),
    }  # fmt: skip
    gp = EventData(
        ak.Record({k: np.asarray(v, np.float64) for k, v in gen.items()}),
        ak.Record({"type": np.full(len(xh), 2)}),
        ak.Record({"type": np.full(n_cl, 2)}),
        ak.Record({"type": np.ones(n_trk)}),
        (yh[hk], hk, e[hk]),
        (yt[tk], tk, np.ones(len(tk))),
        (ck, cl_of_hit[ck], e[ck]),
        ([], []),
    )
    clean, gp_to_obj, _, _, _, _ = assign_genparticles_to_obj_and_merge(gp)
    g = clean.gen_features
    canon = np.stack([np.asarray(ak.to_numpy(g[k]), np.float64) for k in Y], 1)
    yt_out, yc_out = np.zeros((n_trk, len(Y)), np.float32), np.zeros((n_cl, len(Y)), np.float32)
    for i, (it, ic) in enumerate(gp_to_obj):
        cls = map_pdgid_to_candid(int(canon[i, 0]), canon[i, 1])
        if it >= 0:
            yt_out[it] = canon[i]
            yt_out[it, 0] = map_neutral_to_charged(cls)
        else:
            yc_out[ic] = canon[i]
            yc_out[ic, 0] = map_charged_to_neutral(cls)
    yc_out[:, 1] = 0
    kept_e = float(yt_out[:, 6].sum() + yc_out[:, 6].sum())
    return yt_out, yc_out, n_gp - len(gp_to_obj), float(xg[:, G_E].sum()) - kept_e


def candidates(xp, pfo_of_trk, pfo_ids, n_trk, n_cl):
    """Pandora PFO rows in Y order on the first track of the PFO, else on its cluster."""
    yt, yc = np.zeros((n_trk, len(Y)), np.float32), np.zeros((n_cl, len(Y)), np.float32)
    cl_of_pfo = {int(p): i for i, p in enumerate(pfo_ids)}
    first_trk = {}
    for it, p in enumerate(pfo_of_trk):
        if p >= 0:
            first_trk.setdefault(int(p), it)
    for p in range(len(xp)):
        px, py, pz = (float(v) for v in xp[p, P_MOM])
        pt, pabs = np.hypot(px, py), np.sqrt(px * px + py * py + pz * pz)
        if pabs <= 0 or (p not in first_trk and p not in cl_of_pfo):
            continue
        phi, pdg = np.arctan2(py, px), abs(int(xp[p, P_PDG]))
        row = np.zeros(len(Y), np.float32)
        row[2:7] = pt, np.arctanh(np.clip(pz / pabs, -1 + 1e-9, 1 - 1e-9)), np.sin(phi), np.cos(phi), xp[p, P_E]
        if p in first_trk:
            row[0], row[1] = map_neutral_to_charged(map_pdgid_to_candid(pdg, 1.0)), np.sign(xp[p, P_PDG]) or 1.0
            yt[first_trk[p]] = row
        else:
            row[0] = map_charged_to_neutral(map_pdgid_to_candid(pdg, 0.0))
            yc[cl_of_pfo[p]] = row
    return yt, yc


def convert_event(xt, xh, xg, yh, yt, xp, pfo_hit, pfo_trk):
    """One event's record (None if it has no target) and its bookkeeping."""
    pfo_ids, cl_of_hit = np.unique(pfo_hit[pfo_hit >= 0], return_inverse=True)
    full = np.full(len(xh), -1, np.int64)
    full[pfo_hit >= 0] = cl_of_hit
    n_trk, n_cl = len(xt), len(pfo_ids)
    if len(xg) == 0 or n_trk + n_cl == 0:
        return None, {}
    yt_t, yt_c, n_gone, e_gone = targets(xg, xh, yh, yt, full, n_trk, n_cl)
    yc_t, yc_c = candidates(xp, pfo_trk, pfo_ids, n_trk, n_cl)
    e = xh[:, H_E].astype(np.float64)
    rec = {"X_track": track_features(xt), "X_cluster": cluster_features(xh, full, n_cl), "ytarget_track": yt_t, "ytarget_cluster": yt_c,
           "ycand_track": yc_t, "ycand_cluster": yc_c, "genjet": np.zeros((0, 4), np.float32), "targetjet": np.zeros((0, 4), np.float32),
           "cluster_pfo": pfo_ids.astype(np.int64)}  # fmt: skip
    stat = {"targets": len(xg), "targets_merged_or_dropped": int(n_gone), "target_energy": float(xg[:, G_E].sum()),
            "target_energy_not_on_an_input": e_gone, "hit_energy": float(e.sum()), "hit_energy_outside_pfos": float(e[full < 0].sum()),
            "tracks": n_trk, "clusters": n_cl}  # fmt: skip
    return rec, stat


def arr(a, dtype=np.float32):
    a = np.asarray(ak.to_numpy(a), dtype)
    return a if a.size or dtype is np.int64 else np.zeros((0, 32), dtype)


def read_events(path):
    """{column: per-event awkward array}; the public files hold 100 events per row as fixed-size lists."""
    t = pq.read_table(path)
    out = {}
    for k in t.column_names:
        col = t.column(k).combine_chunks()
        out[k] = ak.from_arrow(col.flatten() if pa.types.is_fixed_size_list(col.type) else col)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stats", required=True)
    a = ap.parse_args()
    d = read_events(a.inp)
    number = int(re.findall(r"(\d+)", Path(a.inp).stem)[-1])
    assert number < 16000, "the event key must stay exact in float32"
    recs, stats = [], []
    for i in range(len(d["X_hit"])):
        xt, xh, xg, xp = (arr(d[k][i]) for k in ("X_track", "X_hit", "X_gen", "X_pandora"))
        yh, yt, ph, ptk = (arr(d[k][i], np.int64).reshape(-1) for k in ("ygen_hit", "ygen_track", "pfo_calohit", "pfo_track"))
        rec, stat = convert_event(xt, xh, xg, yh, yt, xp, ph, ptk)
        if rec is None:
            continue
        rec["genmet"] = [float(1000 * number + i)]  # event key, to pair predictions with the input files
        recs.append(rec)
        stats.append(stat)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ak.to_parquet(ak.Array(recs), a.out)
    tot = {k: float(sum(s[k] for s in stats)) for k in stats[0]}
    tot["events"], tot["events_in_file"] = len(stats), len(d["X_hit"])
    json.dump(tot, open(a.stats, "w"), indent=1)
    print(json.dumps(tot))


if __name__ == "__main__":
    main()
