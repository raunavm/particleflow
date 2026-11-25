"""Convert HitPF's CLD files to ColliderML identity records: tracks, one element per calorimeter hit, and gen_target.

Targets are the file's own particles (X_gen, with owners ygen_hit and ygen_track). A target with a track is hosted on its first
track, else on its most energetic hit. The hit layer comes from the hit type code (caloType + 10 caloID + 1000 layout + 10000
layer) and is stored as layer / layers x 48 (ECAL, yoke) or x 36 (HCAL), so the ColliderML layer divisors give the depth
fraction. Track columns 14-16 hold eta, sin phi and cos phi of the track state at the calorimeter.

  python3 convert_hits.py --in pf_tree_10100.parquet --out out/pf_tree_10100.parquet --layers 40,44,14
"""

import argparse
import re
from pathlib import Path

import awkward as ak
import numpy as np

from convert_clusters import read_events
from mlpf.data.target_building import map_charged_to_neutral, map_neutral_to_charged, map_pdgid_to_candid
from mlpf.heptfds.colliderml_utils.utils import N_OFFTRACK_FEATURES

CLASSES = [0, 211, 130, 22, 11, 13]
ODD_LAYERS = {1: 48, 2: 36, 3: 48}  # the input features divide by 36 when E_hcal > E_ecal, else by 48
# HitPF columns (HitPF_datageneration preprocessing/utils.py)
T_PT, T_ETA, T_SIN, T_COS, T_P, T_CALO, T_TANL, T_D0, T_OMEGA, T_Z0 = 1, 2, 3, 4, 5, slice(12, 15), 17, 18, 19, 20
H_ET, H_ETA, H_SIN, H_COS, H_E, H_POS, H_TIME, H_SUB, H_TYPE = 1, 2, 3, 4, 5, slice(6, 9), 9, 10, 11
G_PDG, G_STATUS, G_CHARGE, G_PT, G_ETA, G_PHI, G_E, G_SIM = 0, 1, 2, 3, 4, 5, 8, 9


def decode_type(t):
    """(caloID, layer) from the calorimeter hit type code."""
    t = np.asarray(t, np.int64)
    return (t // 10) % 10, t // 10000


def track_rows(xt):
    out = np.zeros((len(xt), 17), np.float32)
    calo = xt[:, T_CALO]
    r = np.hypot(calo[:, 0], calo[:, 1])
    reached = r > 0
    e_eta = np.where(reached, np.arcsinh(np.divide(calo[:, 2], r, out=np.zeros_like(r), where=reached)), xt[:, T_ETA])
    e_phi = np.where(reached, np.arctan2(calo[:, 1], calo[:, 0]), np.arctan2(xt[:, T_SIN], xt[:, T_COS]))
    out[:, 0] = 1
    out[:, 1:6] = xt[:, [T_PT, T_ETA, T_SIN, T_COS, T_P]]
    out[:, 6], out[:, 7] = xt[:, T_D0], xt[:, T_Z0]
    out[:, 8] = np.pi / 2 - np.arctan(xt[:, T_TANL])
    out[:, 9] = np.sign(xt[:, T_OMEGA]) / np.clip(xt[:, T_P], 1e-9, None)
    out[:, 10], out[:, 11] = xt[:, T_TANL], xt[:, T_OMEGA]
    out[:, 14], out[:, 15], out[:, 16] = e_eta, np.sin(e_phi), np.cos(e_phi)
    return out


def hit_rows(xh, layers, scale):
    """(X rows, X_time_layer rows) of the hits, with the energy scaled per subdetector."""
    out = np.zeros((len(xh), 17), np.float32)
    sub = xh[:, H_SUB].astype(np.int64)
    k = np.array([scale.get(int(s), 1.0) for s in sub], np.float32)
    e = xh[:, H_E] * k
    out[:, 0] = 2
    out[:, 1:6] = xh[:, [H_ET, H_ETA, H_SIN, H_COS, H_E]]
    out[:, 1] *= k
    out[:, 5] = e
    out[:, 6:9] = xh[:, H_POS]
    for col, s in ((10, 1), (11, 2), (12, 3)):
        out[:, col] = np.where(sub == s, e, 0)
    out[:, 13] = 1
    _, layer = decode_type(xh[:, H_TYPE])
    depth = layer / np.array([layers.get(int(s), 1) for s in sub])
    time_layer = np.stack([xh[:, H_TIME], depth * np.array([ODD_LAYERS.get(int(s), 48) for s in sub])], 1).astype(np.float32)
    return out, time_layer


def convert_event(xt, xh, xg, yh, yt, layers, scale=None):
    """One event's record; hits with no energy are dropped, as in the identity mode."""
    keep = xh[:, H_E] > 0
    xh, yh = xh[keep], yh[keep]
    n_trk, n_hit, n_gen = len(xt), len(xh), len(xg)
    X_hit, tl_hit = hit_rows(xh, layers, scale or {})
    e = X_hit[:, 5].astype(np.float64)
    owned = yh >= 0
    first_trk = np.full(n_gen, -1, np.int64)
    for it in range(n_trk)[::-1]:
        if yt[it] >= 0:
            first_trk[yt[it]] = it
    gen = np.zeros((n_gen, 10), np.float32)
    own_cls = [CLASSES.index(map_pdgid_to_candid(abs(int(p)), c)) for p, c in zip(xg[:, G_PDG], xg[:, G_CHARGE])]
    gen[:, 0], gen[:, 1], gen[:, 2], gen[:, 3] = own_cls, xg[:, G_CHARGE], xg[:, G_PT], xg[:, G_ETA]
    gen[:, 4], gen[:, 5], gen[:, 6] = np.sin(xg[:, G_PHI]), np.cos(xg[:, G_PHI]), xg[:, G_E]
    gen[:, 8], gen[:, 9] = first_trk >= 0, np.bincount(yh[owned], e[owned], n_gen)
    y = np.zeros((n_trk + n_hit, 14), np.float32)
    y[:n_trk, 13] = yt + 1
    y[n_trk:, 13] = yh + 1
    for g in range(n_gen):
        cls = CLASSES[own_cls[g]]
        if first_trk[g] >= 0:
            row, cls, charge = first_trk[g], map_neutral_to_charged(cls), xg[g, G_CHARGE]
        else:
            hits = np.flatnonzero(yh == g)
            if len(hits) == 0:
                continue  # a set target that no element hosts
            row, cls, charge = n_trk + hits[np.argmax(e[hits])], map_charged_to_neutral(cls), 0.0
        y[row, :13] = [CLASSES.index(cls), charge, *gen[g, 2:7], 0, xg[g, G_STATUS], xg[g, G_SIM], gen[g, 8], gen[g, 9], 0]
    return {
        "X": np.concatenate([track_rows(xt), X_hit]),
        "ytarget": y,
        "ycand": np.zeros_like(y),
        "genjets": np.zeros((0, 4), np.float32),
        "targetjets": np.zeros((0, 4), np.float32),
        "gen_target": gen,
        "gen_target_track": first_trk.astype(np.int32),
        "X_time_layer": np.concatenate([np.zeros((n_trk, 2), np.float32), tl_hit]),
        "frac_elem": np.zeros(0, np.int32),
        "frac_target": np.zeros(0, np.int32),
        "frac": np.zeros(0, np.float32),
        "X_offtrack": np.zeros((0, N_OFFTRACK_FEATURES), np.float32),
        "offtrack_target": np.zeros(0, np.int32),
        "offtrack_own": np.zeros(0, np.int32),
        "extras_stored": 1,
    }


def arr(a, width, dtype=np.float32):
    a = np.asarray(ak.to_numpy(a), dtype)
    return a.reshape(-1, width) if width else a.reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", required=True, help="layers of ECAL, HCAL, yoke")
    ap.add_argument("--energy-scale", default="1,1,1", help="hit energy scale of ECAL, HCAL, yoke")
    ap.add_argument("--number", type=int, help="file number for the event key (default: the last number in the file name)")
    a = ap.parse_args()
    layers = dict(zip((1, 2, 3), (int(x) for x in a.layers.split(","))))
    scale = dict(zip((1, 2, 3), (float(x) for x in a.energy_scale.split(","))))
    d = read_events(a.inp)
    number = a.number if a.number is not None else int(re.findall(r"(\d+)", Path(a.inp).stem)[-1])
    assert number < 16000, "the event key must stay exact in float32"
    recs = []
    for i in range(len(d["X_hit"])):
        xt, xh, xg = arr(d["X_track"][i], 25), arr(d["X_hit"][i], 12), arr(d["X_gen"][i], 21)
        yh, yt = arr(d["ygen_hit"][i], 0, np.int64), arr(d["ygen_track"][i], 0, np.int64)
        if len(xg) == 0 or len(xt) + len(xh) == 0:
            continue
        rec = convert_event(xt, xh, xg, yh, yt, layers, scale)
        rec["genmet"], rec["event_id"] = float(1000 * number + i), 1000 * number + i  # event key, to pair predictions with the input files
        recs.append(rec)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ak.to_parquet(ak.Array(recs), a.out)
    print(a.out, len(recs), "events")


if __name__ == "__main__":
    main()
