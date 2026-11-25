"""Visible energy and mass resolution per event from HitPF's output tables, for HitPF and Pandora.

A table has one row per target (prediction NaN when missed) and one row per unmatched reconstructed particle (target NaN).
Per event, E_reco sums the reconstructed energies of all rows and E_true the target energies. Masses come from the summed
massless four-vectors along each row's direction. Reports the median, half the 16-84% width over the median, and a Gaussian
core fit, with bootstrap errors.

  python3 repro_event_level.py --hitpf p0_0_None.pt p1_0_None.pt --pandora p0_0_None_pandora.pt p1_0_None_pandora.pt --out ev.json
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

N_BOOT = 200


def four_momentum(e, direction):
    d = np.asarray(direction.tolist(), np.float64)
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    unit = np.divide(d, norm, out=np.zeros_like(d), where=norm > 0)
    return np.concatenate([e[:, None], e[:, None] * unit], axis=1)


def mass(p4):
    return np.sqrt(np.clip(p4[0] ** 2 - (p4[1:] ** 2).sum(), 0, None))


def per_event(files, e_col, pos_col):
    """(E_reco / E_true, M_reco / M_true) per event over the tables of one method."""
    ratios = []
    for f in files:
        df = pd.read_pickle(f)
        for _, ev in df.groupby(["step", "number_batch"]):
            t = ev[~np.isnan(ev["true_showers_E"].values)]
            r = ev[~np.isnan(ev[e_col].values)]
            pt = four_momentum(t["true_showers_E"].values.astype(np.float64), t["true_pos"]).sum(0)
            pr = four_momentum(r[e_col].values.astype(np.float64), r[pos_col]).sum(0)
            if pt[0] > 0 and mass(pt) > 0:
                ratios.append((pr[0] / pt[0], mass(pr) / mass(pt)))
    return np.array(ratios)


def width(x):
    q16, q50, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    return q50, (q84 - q16) / 2 / q50


def core_fit(x):
    med, w = width(x)
    core = x[(x > med * (1 - 2 * w)) & (x < med * (1 + 2 * w))]
    h, edges = np.histogram(core, bins=int(np.clip(len(core) // 25, 10, 60)))
    c = (edges[1:] + edges[:-1]) / 2
    try:
        (_, mu, s), _ = curve_fit(lambda v, a, m, s: a * np.exp(-0.5 * ((v - m) / s) ** 2), c, h, p0=(h.max(), med, w * med), maxfev=5000)
    except RuntimeError:
        return np.nan, np.nan
    return mu, abs(s) / mu


def summary(x, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, fn in (("quantile", width), ("gauss_core", core_fit)):
        mu, res = fn(x)
        boot = [fn(x[rng.integers(0, len(x), len(x))])[1] for _ in range(N_BOOT)]
        out[name] = {"median_or_mu": float(mu), "sigma_over_mu": float(res), "sigma_over_mu_err": float(np.nanstd(boot))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hitpf", nargs="+", required=True)
    ap.add_argument("--pandora", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for method, files, e_col, pos_col in (
        ("hitpf", a.hitpf, "calibrated_E", "pred_pos_matched"),
        ("pandora", a.pandora, "pandora_calibrated_pfo", "pandora_calibrated_pos"),
    ):
        r = per_event(files, e_col, pos_col)
        res[method] = {"events": len(r), "visible_energy": summary(r[:, 0]), "visible_mass": summary(r[:, 1])}
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
