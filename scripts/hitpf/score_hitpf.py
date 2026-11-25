"""Score Pandora or MLPF on HitPF's CLD evaluation files with HitPF's matching on node labels.

Nodes are an event's calorimeter hits (muon hits included) then its tracks. Targets are the X_gen rows, linked to nodes by
ygen_hit and ygen_track. A method gives one label per node (0 = noise) and one particle per label, plus particles with no
nodes. The matching is HitPF's (shower_matching.py): IoU on node counts, values below 0.25 set to 0, Hungarian assignment,
pairs with IoU > 0 kept. Every unmatched particle is a fake.

  python3 score_hitpf.py --eval-dir EVAL --method pandora --out pandora.parquet
  python3 score_hitpf.py --eval-dir EVAL --method mlpf --preds PREDS_DIR --out mlpf.parquet
"""

import argparse
import glob
import re
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from convert_clusters import read_events

IOU_MIN = 0.25
CLASSES = [0, 211, 130, 22, 11, 13]  # none, charged hadron, neutral hadron, photon, electron, muon
CHARGED_PDG = {11, 13, 211, 321, 2212}
G_PDG, G_CHARGE, G_ETA, G_E = 0, 2, 4, 8
P_PDG, P_E = 0, 7
T_P = 5


def cls_of(pdg, charge):
    """Index into CLASSES of a PDG id and charge, with HitPF's five classes."""
    pdg = abs(int(pdg))
    if pdg == 0:
        return 0
    if pdg in (22, 11, 13):
        return CLASSES.index(pdg)
    return 1 if charge != 0 else 2


def match(node_target, node_label):
    """{label: target} of HitPF's matching; labels and targets are the node values above 0."""
    keep = (node_target > 0) & (node_label > 0)
    targets, labels = np.unique(node_target[node_target > 0]), np.unique(node_label[node_label > 0])
    if len(targets) == 0 or len(labels) == 0:
        return {}
    n_t = np.array([(node_target == t).sum() for t in targets])
    n_l = np.array([(node_label == lab).sum() for lab in labels])
    inter = np.zeros((len(labels), len(targets)))
    np.add.at(inter, (np.searchsorted(labels, node_label[keep]), np.searchsorted(targets, node_target[keep])), 1)
    iou = inter / (n_l[:, None] + n_t[None, :] - inter)
    iou[iou < IOU_MIN] = 0
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] > 0
    return {int(labels[i]): int(targets[j]) for i, j in zip(r[ok], c[ok])}


def score_event(node_target, node_label, particles, xg):
    """(target rows, particle rows); particles are (label, class, energy) with label 0 for no nodes."""
    m = match(node_target, node_label)
    reco_of = {t: lab for lab, t in m.items()}
    by_label = {p[0]: i for i, p in enumerate(particles) if p[0] > 0}
    trows = []
    for g in range(len(xg)):
        lab = reco_of.get(g + 1, 0)
        p = particles[by_label[lab]] if lab else (0, 0, np.nan)
        trows.append({"target": g, "cls": cls_of(xg[g, G_PDG], xg[g, G_CHARGE]), "E": float(xg[g, G_E]), "eta": float(xg[g, G_ETA]),
                      "matched": lab > 0, "reco_cls": p[1], "reco_E": float(p[2])})  # fmt: skip
    prows = [{"cls": c, "E": float(e), "matched": lab > 0 and lab in m} for lab, c, e in particles]
    return trows, prows


def pandora_event(ev):
    """Node labels are the PFO index + 1, with one particle per PFO that owns a node."""
    pfo = np.concatenate([ev["pfo_calohit"], ev["pfo_track"]])
    xp = ev["X_pandora"]
    owned = np.unique(pfo[pfo >= 0])
    particles = [(int(p) + 1, cls_of(xp[p, P_PDG], abs(int(xp[p, P_PDG])) in CHARGED_PDG), float(xp[p, P_E])) for p in owned]
    return pfo + 1, particles


def mlpf_event(ev, pred):
    """Node labels are Pandora's PFOs, and MLPF decides which PFOs are particles, with what class and energy.

    pred is (elemtype, track p, class index, energy) per element of convert_clusters.py, tracks then clusters. A track in no
    PFO is its own label. A PFO takes the attributes of its first predicted track, else of its cluster. Each further particle
    predicted on the same PFO has no nodes.
    """
    ph, pt = ev["pfo_calohit"], ev["pfo_track"]
    pfo_ids = np.unique(ph[ph >= 0])
    elemtype, p, cls, energy = pred
    assert (elemtype == 1).sum() == len(pt) and (elemtype == 2).sum() == len(pfo_ids), "elements do not match the event"
    assert np.allclose(p[elemtype == 1], ev["X_track"][:, T_P], rtol=1e-4), "track order differs from the event"
    top = int(max(pfo_ids.max(initial=-1), pt.max(initial=-1))) + 1
    trk_label = np.where(pt >= 0, pt + 1, top + 1 + np.arange(len(pt)))
    elem_label = np.concatenate([trk_label, pfo_ids + 1])
    particles, taken = [], set()
    for i in np.flatnonzero(cls > 0):
        lab = int(elem_label[i])
        particles.append((0 if lab in taken else lab, int(cls[i]), float(energy[i])))
        taken.add(lab)
    labels = np.concatenate([np.where(ph >= 0, ph + 1, 0), trk_label])
    labels[~np.isin(labels, list(taken))] = 0  # PFOs with no predicted particle are noise
    return labels, particles


def rows(x):
    """A 2-D float array; an empty list becomes zero rows of 32 columns."""
    x = np.asarray(ak.to_numpy(x), np.float64)
    return x if x.ndim == 2 else np.zeros((0, 32))


def read_eval(path):
    """(row, per-event numpy arrays) of an evaluation file."""
    d = read_events(path)
    for i in range(len(d["X_gen"])):
        ev = {k: rows(d[k][i]) for k in ("X_gen", "X_pandora", "X_track")}
        ev.update({k: np.asarray(ak.to_numpy(d[k][i]), np.int64).reshape(-1) for k in ("ygen_hit", "ygen_track", "pfo_calohit", "pfo_track")})
        yield i, ev


def load_preds(preds_dir):
    """{event key: (elemtype, track p, class index, energy)} from the test parquet files of the training script."""
    out = {}
    for f in sorted(glob.glob(f"{preds_dir}/**/*.parquet", recursive=True)):
        a = ak.from_parquet(f, columns=["inputs", "particles", "genmet"])
        for x, p, k in zip(a["inputs"], a["particles"]["pred"], a["genmet"]):
            out[int(round(float(k)))] = (
                np.asarray(x[:, 0]),
                np.asarray(x[:, 5]),
                np.asarray(p["cls_id"], np.int64),
                np.asarray(p["energy"], np.float64),
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--method", choices=("pandora", "mlpf"), required=True)
    ap.add_argument("--preds", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    preds = {}
    for d in a.preds:
        preds.update(load_preds(d))
    trows, prows = [], []
    for f in sorted(Path(a.eval_dir).glob("*.parquet")):
        number = int(re.findall(r"(\d+)", f.stem)[-1])
        for i, ev in read_eval(f):
            key, xg = 1000 * number + i, ev["X_gen"]
            node_target = np.concatenate([ev["ygen_hit"], ev["ygen_track"]]) + 1
            if a.method == "pandora":
                labels, particles = pandora_event(ev)
            elif key in preds:
                labels, particles = mlpf_event(ev, preds[key])
            else:
                continue  # dropped by the conversion, with no target or no element
            t, p = score_event(node_target, labels, particles, xg)
            trows += [dict(r, event=key) for r in t]
            prows += [dict(r, event=key) for r in p]
    pd.DataFrame(trows).to_parquet(a.out.replace(".parquet", "_targets.parquet"))
    pd.DataFrame(prows).to_parquet(a.out.replace(".parquet", "_particles.parquet"))


if __name__ == "__main__":
    main()
