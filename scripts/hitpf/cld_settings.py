"""Measure the CLD settings of the hits model on HitPF's training files, from truth and inputs only.

Reports the hit type decoding (caloID against the subdetector column, layers per calorimeter), the largest hit energy per
subdetector, the energy scale per subdetector, the seed coverage on a grid of local-maximum radii and slot counts, and the
95% quantile of |log(reco / true energy)| per class.

  python3 cld_settings.py --files RAW/*.parquet --out cld_settings.json
"""

import argparse
import json

import numpy as np

from convert_clusters import read_events
from convert_hits import CLASSES, G_CHARGE, G_E, G_PDG, H_E, H_SUB, H_TYPE, T_P, convert_event, decode_type
from mlpf.data.target_building import map_pdgid_to_candid
from mlpf.model.seeding import local_max

RADII, SLOTS = (0.005, 0.01, 0.02, 0.03, 0.05), (64, 128, 256, 512, 1024, 2048)
MASS = {1: 0.13957, 4: 0.000511, 5: 0.10566}


def events(files):
    for f in files:
        d = read_events(f)
        for i in range(len(d["X_hit"])):

            def get(k, w, t=np.float32):
                x = np.asarray(d[k][i], t)
                return x.reshape(-1, w) if w else x.reshape(-1)

            yield get("X_track", 25), get("X_hit", 12), get("X_gen", 21), get("ygen_hit", 0, np.int64), get("ygen_track", 0, np.int64)


def seeds(X, r, budget):
    """Seeded rows: tracks, then calorimeter local maxima within dR r, then the other hits, each by the slot proposal score."""
    trk, calo = X[:, 0] == 1, X[:, 0] == 2
    score = np.log1p(np.abs(X[:, 1])) + np.log1p(np.abs(X[:, 5]))
    peak = calo & local_max(X, calo, r)
    groups = [np.flatnonzero(m) for m in (trk, peak, calo & ~peak)]
    return np.concatenate([g[np.argsort(-score[g], kind="stable")] for g in groups])[:budget]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-coverage", type=float, default=0.947, help="seed coverage the chosen slot count must reach")
    a = ap.parse_args()
    sub_all, id_all, layer_all, e_all = [], [], [], []
    num, den = np.zeros(4), np.zeros(4)
    logr = {c: [] for c in range(1, 6)}
    cov = {(r, k): [] for r in RADII for k in SLOTS}
    n_ev = 0
    for xt, xh, xg, yh, yt in events(sorted(a.files)):
        if len(xg) == 0:
            continue
        n_ev += 1
        sub, e = xh[:, H_SUB].astype(np.int64), xh[:, H_E].astype(np.float64)
        calo_id, layer = decode_type(xh[:, H_TYPE])
        sub_all.append(sub), id_all.append(calo_id), layer_all.append(layer), e_all.append(e)
        owned = yh >= 0
        e_own = np.bincount(yh[owned], e[owned], len(xg))
        for s in (1, 2, 3):
            m = owned & (sub == s)
            num[s] += e[m].sum()
            frac = np.divide(np.bincount(yh[m], e[m], len(xg)), e_own, out=np.zeros(len(xg)), where=e_own > 0)
            den[s] += (frac * xg[:, G_E]).sum()
        trk_of = {int(g): it for it, g in enumerate(yt) if g >= 0}
        for g in range(len(xg)):
            c = CLASSES.index(map_pdgid_to_candid(abs(int(xg[g, G_PDG])), xg[g, G_CHARGE]))
            reco = np.hypot(xt[trk_of[g], T_P], MASS[c]) if g in trk_of and c in MASS else e_own[g]
            if reco > 0 and xg[g, G_E] > 0:
                logr[c].append(abs(np.log(reco / xg[g, G_E])))
        rec = convert_event(xt, xh, xg, yh, yt, {1: 1, 2: 1, 3: 1})
        targets = np.arange(1, len(rec["gen_target"]) + 1)
        for r in RADII:
            for k in SLOTS:
                cov[(r, k)].append(np.isin(targets, rec["ytarget"][seeds(rec["X"], r, k), 13]))
    sub, calo_id, layer, e = (np.concatenate(x) for x in (sub_all, id_all, layer_all, e_all))
    out = {"events": n_ev, "files": len(a.files), "type_caloID_agrees_with_subdetector": float((calo_id == sub).mean())}
    out["layers"] = {str(s): int(layer[sub == s].max()) + 1 for s in (1, 2, 3) if (sub == s).any()}
    out["saturation"] = {}
    for s in (1, 2, 3):
        es = e[sub == s]
        if len(es):
            top = es.max()
            out["saturation"][str(s)] = {"max_gev": float(top), "share_within_0.1pct_of_max": float((es >= 0.999 * top).mean())}
    out["energy_scale"] = {str(s): float(num[s] / den[s]) for s in (1, 2, 3) if den[s] > 0}
    out["coverage"] = {f"r{r:g}_k{k}": float(np.concatenate(v).mean()) for (r, k), v in cov.items()}
    ok = [k for r in RADII for k in SLOTS if out["coverage"][f"r{r:g}_k{k}"] >= a.min_coverage]
    k = min(ok) if ok else SLOTS[-1]
    r = max(RADII, key=lambda x: (out["coverage"][f"r{x:g}_k{k}"], -x))
    out["choice"] = {"slots": k, "radius": r, "coverage": out["coverage"][f"r{r:g}_k{k}"], "shortfall": not ok}
    out["w_class"] = {str(c): float(np.quantile(v, 0.95)) for c, v in logr.items() if v}
    out["w_class_targets"] = {str(c): len(v) for c, v in logr.items()}
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
