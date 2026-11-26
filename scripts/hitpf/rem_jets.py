"""Jet response of two exclusive VLC jets per event, from HitPF's own output tables (HitPF and Pandora only).

Follows arXiv 2610.41889 Sec. 5.1.8: VLC jets (R = 1.1, beta = gamma = 1) on all reconstructed particles and on all targets,
jets paired one-to-one by the smallest summed dR, every pair within 0.3 or the event is dropped. JES and JER are the mean
and sigma/mu of a Gaussian fitted to E_reco/E_ref over mu +- 1.25 sigma, iterated (a binned fit, an unbinned one beside it);
sigma_68 and RMS_90 beside them.
Particles are massless along their direction.

  python3 rem_jets.py --hitpf p*0_0_None.pt --pandora p*0_0_None_pandora.pt --out jets.json
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, linear_sum_assignment, minimize
from scipy.special import ndtr

from repro_event_level import four_momentum

R, BETA, GAMMA, DR_MAX, CORE, N_BOOT = 1.1, 1.0, 1.0, 0.3, 1.25, 200
REM = {"hitpf": (2.25, 0.11), "pandora": (2.9, 0.2)}  # JER in percent and its error, arXiv 2610.41889 Sec. 7 and Table 14
ALLOWANCE = 0.15
BINS_PER_SIGMA, GRID_SIGMAS, MAX_BOOT_FAILED = 10, 10, 10


def vlc_jets(p4, njets=2, members=False):
    """Exclusive VLC jets as (E, px, py, pz) rows, with fjcontrib's ValenciaPlugin distances and the E-scheme.

    With members, also returns the jet index of every input row, -1 for a row removed to the beam.
    """
    jets = [np.asarray(p, np.float64) for p in p4]
    rows = [[i] for i in range(len(jets))]
    while len(jets) > njets:
        a = np.array(jets)
        e, p = a[:, 0], np.linalg.norm(a[:, 1:], axis=1)
        unit = a[:, 1:] / p[:, None]
        e2b = e ** (2 * BETA)
        dij = 2 * np.minimum(e2b[:, None], e2b[None, :]) * (1 - unit @ unit.T) / R**2
        dij[np.tril_indices(len(jets))] = np.inf
        dib = e2b * (np.hypot(a[:, 1], a[:, 2]) / p) ** (2 * GAMMA)
        i, j = np.unravel_index(np.argmin(dij), dij.shape)
        if dib.min() < dij[i, j]:
            k = int(np.argmin(dib))
            jets.pop(k)
            rows.pop(k)
        else:
            jets[i] = jets[i] + jets[j]
            rows[i] += rows.pop(j)
            jets.pop(j)
    out = np.array(jets).reshape(-1, 4)
    if not members:
        return out
    index = np.full(len(p4), -1)
    for k, r in enumerate(rows):
        index[r] = k
    return out, index


def eta_phi(j):
    p = np.linalg.norm(j[:, 1:], axis=1)
    return np.arctanh(np.clip(j[:, 3] / p, -1 + 1e-15, 1 - 1e-15)), np.arctan2(j[:, 2], j[:, 1])


def jet_response(reco, ref):
    """E_reco/E_ref of the paired jets, or None when a reference jet has no reconstructed jet within dR 0.3."""
    if len(ref) == 0 or len(reco) < len(ref):
        return None
    (e1, f1), (e2, f2) = eta_phi(ref), eta_phi(reco)
    dphi = f1[:, None] - f2[None, :]
    dr = np.hypot(e1[:, None] - e2[None, :], np.arctan2(np.sin(dphi), np.cos(dphi)))
    r, c = linear_sum_assignment(dr)
    if (dr[r, c] >= DR_MAX).any():
        return None
    return reco[c, 0] / ref[r, 0]


def clean(p4):
    """Rows with finite values, positive energy and a direction."""
    ok = np.isfinite(p4).all(1) & (p4[:, 0] > 0) & (np.linalg.norm(p4[:, 1:], axis=1) > 0)
    return p4[ok]


def responses(files, e_col, pos_col):
    """{(file index, step, number in batch): responses or None} over the tables of one method."""
    out = {}
    for k, f in enumerate(files):
        df = pd.read_pickle(f)
        for (step, nb), ev in df.groupby(["step", "number_batch"]):
            t = ev[~np.isnan(ev["true_showers_E"].values)]
            r = ev[~np.isnan(ev[e_col].values)]
            ref = vlc_jets(clean(four_momentum(t["true_showers_E"].values.astype(np.float64), t["true_pos"])))
            reco = vlc_jets(clean(four_momentum(r[e_col].values.astype(np.float64), r[pos_col])))
            if len(ref) == 2:
                out[(k, float(step), float(nb))] = jet_response(reco, ref)
    return out


def core_fit(x):
    """(mu, sigma) of a Gaussian fitted by unbinned likelihood inside mu +- 1.25 sigma, iterated until stable."""
    q16, mu, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    s = (q84 - q16) / 2
    for _ in range(100):
        lo, hi = mu - CORE * s, mu + CORE * s
        v = x[(x > lo) & (x < hi)]

        def nll(p):
            m, sd = p[0], abs(p[1])
            norm = ndtr((hi - m) / sd) - ndtr((lo - m) / sd)
            return len(v) * np.log(sd * max(norm, 1e-300)) + ((v - m) ** 2).sum() / (2 * sd**2)

        m, sd = minimize(nll, (mu, s), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9}).x
        done = abs(m - mu) < 1e-4 * abs(mu) and abs(abs(sd) - s) < 1e-4 * s
        mu, s = m, abs(sd)
        if done:
            break
    return mu, s


def core_fit_binned(x):
    """The same fit by least squares on a histogram: bins of a tenth of the half 16-84% width on a grid fixed at the median.

    A pass fits the bins whose centers lie inside mu +- 1.25 sigma. It stops when the set of bins repeats; over a cycle of
    several sets the fitted values are averaged. NaN when the fit fails or fewer than 5 bins are left.
    """
    q16, mu, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    s = (q84 - q16) / 2
    edges = mu + s / BINS_PER_SIGMA * np.arange(-GRID_SIGMAS * BINS_PER_SIGMA, GRID_SIGMAS * BINS_PER_SIGMA + 1)
    h, _ = np.histogram(x, bins=edges)
    c = (edges[1:] + edges[:-1]) / 2
    seen, fits = [], []
    for _ in range(100):
        sel = (c >= mu - CORE * s) & (c <= mu + CORE * s)
        key = (int(np.argmax(sel)), int(sel.sum()))
        if key in seen:
            return tuple(np.mean(fits[seen.index(key) :], axis=0))
        if sel.sum() < 5:
            break
        try:
            (_, mu, s), _ = curve_fit(
                lambda v, a, m, sd: a * np.exp(-0.5 * ((v - m) / sd) ** 2), c[sel], h[sel], p0=(h[sel].max(), mu, s), maxfev=5000
            )
        except RuntimeError:
            break
        s = abs(s)
        seen.append(key)
        fits.append((mu, s))
    return np.nan, np.nan


def narrowest(x, frac):
    """The values inside the narrowest interval holding a fraction of them."""
    x = np.sort(x)
    n = int(np.ceil(frac * len(x)))
    i = int(np.argmin(x[n - 1 :] - x[: len(x) - n + 1]))
    return x[i : i + n]


def sigma68(x):
    v = narrowest(x, 0.68)
    return (v[-1] - v[0]) / 2 / np.median(x)


def rms90(x):
    v = narrowest(x, 0.90)
    return v.std() / v.mean()


FITS = {"binned": core_fit_binned, "unbinned": core_fit}  # the binned fit decides, the unbinned one is read beside it


def jer(x, fit=core_fit_binned):
    mu, s = fit(x)
    return 100 * s / mu


def summary(resp, seed=0):
    """Table 14's four numbers for one method, JES and JER under both fits, JER with its event-bootstrap error."""
    used = [v for v in resp.values() if v is not None]
    x = np.concatenate(used)
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, len(used), len(used)) for _ in range(N_BOOT)]
    out = {"events": len(resp), "events_used": len(used), "sigma68_pct": float(100 * sigma68(x)), "RMS90_pct": float(100 * rms90(x))}
    for name, fit in FITS.items():
        boot = np.array([jer(np.concatenate([used[i] for i in pick]), fit) for pick in picks])
        out[name] = {
            "JES": float(fit(x)[0]),
            "JER_pct": float(jer(x, fit)),
            "JER_pct_err": float(np.nanstd(boot)) if np.isnan(boot).sum() <= MAX_BOOT_FAILED else float("nan"),
            "boot_failed": int(np.isnan(boot).sum()),
        }
    return out


def paired_difference(a, b, fit=core_fit_binned, seed=1):
    """Bootstrap 2.5 and 97.5 percentiles of JER(b) - JER(a), resampling the events both methods have."""
    keys = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(N_BOOT):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        xa = np.concatenate([a[k] for k in pick if a[k] is not None])
        xb = np.concatenate([b[k] for k in pick if b[k] is not None])
        diffs.append(jer(xb, fit) - jer(xa, fit))
    return [float(q) for q in np.quantile(diffs, [0.025, 0.975])]


def inside(value, err, rem, rem_err):
    return bool(abs(value - rem) <= 2 * np.hypot(rem_err, err) + ALLOWANCE)


def verdict(res, diff):
    """Whether HitPF and Pandora both land near the published values, with Pandora wider than HitPF, under both fits.

    offset is the measured minus the published value, with the error of the difference. margin is the largest offset.
    """
    out = {"offset": {}}
    for name in FITS:
        for m, (rem, rem_err) in REM.items():
            r = res[m][name]
            out[f"{m}_{name}"] = inside(r["JER_pct"], r["JER_pct_err"], rem, rem_err)
            out["offset"][f"{m}_{name}"] = [float(r["JER_pct"] - rem), float(np.hypot(r["JER_pct_err"], rem_err))]
        out[f"pandora_wider_{name}"] = bool(diff[name][0] > 0)
    out["margin"] = float(max(abs(o[0]) for o in out["offset"].values()))
    out["both_inside"] = all(v for k, v in out.items() if k not in ("offset", "margin"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hitpf", nargs="+", required=True)
    ap.add_argument("--pandora", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    resp = {
        "hitpf": responses(sorted(a.hitpf), "calibrated_E", "pred_pos_matched"),
        "pandora": responses(sorted(a.pandora), "pandora_calibrated_pfo", "pandora_calibrated_pos"),
    }
    res = {m: summary(r) for m, r in resp.items()}
    diff = {name: paired_difference(resp["hitpf"], resp["pandora"], fit) for name, fit in FITS.items()}
    res["pandora_minus_hitpf_JER_pct_95"] = diff
    res["verdict"] = verdict(res, diff)
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
