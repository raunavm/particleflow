import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hitpf"))
from rem_jets import core_fit, core_fit_binned, inside, jet_response, responses, rms90, sigma68, summary, verdict, vlc_jets  # noqa: E402


def p4(e, theta, phi):
    return [e, e * np.sin(theta) * np.cos(phi), e * np.sin(theta) * np.sin(phi), e * np.cos(theta)]


def test_vlc_merges_the_close_pair_and_drops_the_forward_particle():
    # d(30, 10) = 2 * 100 * (1 - cos 0.1) / 1.21 = 0.83; the forward particle has d_iB = sin^2(0.01) = 1e-4 and goes first
    parts = np.array([p4(30, np.pi / 2, 0.0), p4(10, np.pi / 2, 0.1), p4(40, np.pi / 2, np.pi), p4(1, 0.01, 0.0)])
    jets = vlc_jets(parts)
    assert len(jets) == 2
    assert np.allclose(sorted(jets[:, 0]), [40, 40])
    assert np.allclose(jets.sum(0), parts[:3].sum(0))
    jets, index = vlc_jets(parts, members=True)
    assert index[0] == index[1] != index[2] and index[3] == -1 and set(index[:3]) == {0, 1}
    assert np.allclose(jets[index[2]], parts[2])


def test_vlc_merges_before_the_beam_when_the_pair_distance_is_smaller():
    # two soft central particles 0.01 apart: d_ij = 2 * 1 * (1 - cos 0.01) / 1.21 = 8e-5, below every d_iB (1 at least)
    parts = np.array([p4(1, np.pi / 2, 0.0), p4(1, np.pi / 2, 0.01), p4(20, np.pi / 2, 2.0), p4(20, np.pi / 2, -2.0)])
    assert np.allclose(sorted(vlc_jets(parts, njets=3)[:, 0]), [2, 20, 20])
    # then the merged pair has d_iB = 4, below its distance to either hard particle (2 * 4 * (1 - cos 2) / 1.21 = 9.4)
    assert np.allclose(vlc_jets(parts)[:, 0], [20, 20])


def test_jet_response_pairs_by_angle_and_needs_every_pair_within_dr():
    ref = np.array([p4(45, np.pi / 2, 0.0), p4(46, np.pi / 2, np.pi)])
    reco = np.array([p4(50.6, np.pi / 2, np.pi + 0.05), p4(40.5, np.pi / 2, 0.02)])  # listed in the other order
    assert np.allclose(jet_response(reco, ref), [0.9, 1.1])
    far = np.array([p4(50.6, np.pi / 2, np.pi + 0.05), p4(40.5, np.pi / 2, 0.4)])
    assert jet_response(far, ref) is None
    assert jet_response(reco[:1], ref) is None


def test_core_fit_recovers_a_gaussian_core_under_wide_tails():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(1.0, 0.02, 40000), rng.normal(0.97, 0.15, 2000)])
    for fit in (core_fit, core_fit_binned):
        mu, s = fit(x)
        assert abs(mu - 1.0) < 5e-4 and abs(s - 0.02) < 8e-4
    mu, s = core_fit(rng.normal(1.0, 0.02, 200000))
    assert abs(s - 0.02) < 2e-4


def test_binned_fit_sees_only_the_histogram():
    # bins are a tenth of the half 16-84% width from the median: moving values inside their bin changes nothing
    rng = np.random.default_rng(1)
    x = rng.normal(1.0, 0.02, 20000)
    q16, med, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    w = (q84 - q16) / 20
    k = np.floor((x - med) / w)
    y = np.where(np.isin(k, [-11, -10, -9, -1, 0, 9, 10]), x, med + (k + 0.5) * w)  # the bins holding the quantiles stay
    assert np.array_equal(np.quantile(y, [0.16, 0.5, 0.84]), [q16, med, q84])
    assert np.allclose(core_fit_binned(x), core_fit_binned(y), rtol=1e-9)


def test_summary_and_verdict_need_both_fits():
    rng = np.random.default_rng(2)
    resp = {m: {k: rng.normal(1.0, w, 2) for k in range(1500)} for m, w in (("hitpf", 0.0225), ("pandora", 0.029))}
    resp["hitpf"][0] = None  # an event with an unpaired reference jet
    res = {m: summary(r) for m, r in resp.items()}
    assert res["hitpf"]["events"] == 1500 and res["hitpf"]["events_used"] == 1499
    for m, w in (("hitpf", 2.25), ("pandora", 2.9)):
        for fit in ("binned", "unbinned"):
            r = res[m][fit]
            assert abs(r["JER_pct"] - w) < 4 * r["JER_pct_err"] and 0.02 < r["JER_pct_err"] < 0.15 and r["boot_failed"] == 0
    v = verdict(res, {"binned": [0.3, 0.9], "unbinned": [0.3, 0.9]})
    assert v["both_inside"] and len(v["offset"]) == 4
    assert np.isclose(v["offset"]["pandora_binned"][0], res["pandora"]["binned"]["JER_pct"] - 2.9)
    assert np.isclose(v["margin"], max(abs(o[0]) for o in v["offset"].values()))
    res["pandora"]["unbinned"]["JER_pct"] = 3.9  # one fit outside is enough
    assert not verdict(res, {"binned": [0.3, 0.9], "unbinned": [0.3, 0.9]})["both_inside"]
    res["pandora"]["unbinned"]["JER_pct"] = 2.9
    assert not verdict(res, {"binned": [0.3, 0.9], "unbinned": [-0.1, 0.9]})["both_inside"]


def test_tail_measures_on_known_values():
    core = np.linspace(0.99, 1.01, 93)
    x = np.concatenate([core, [0.1, 0.2, 0.3, 0.4, 0.5, 2.0, 3.0, 4.0, 5.0, 6.0]])  # 103 values, median 1
    step = 0.02 / 92
    assert np.isclose(sigma68(x), 70 * step / 2)  # 68% of 103 is 71 neighbors, 70 steps
    assert np.isclose(rms90(x), core.std() / core.mean())  # 90% of 103 is the 93 core values


def test_tolerance_is_two_sigma_of_the_difference_plus_the_allowance():
    assert inside(2.25 + 2 * np.hypot(0.11, 0.11) + 0.149, 0.11, 2.25, 0.11)
    assert not inside(2.25 + 2 * np.hypot(0.11, 0.11) + 0.151, 0.11, 2.25, 0.11)


def test_responses_from_a_table_with_a_known_answer(tmp_path):
    # one event: two back-to-back targets, both reconstructed 10% high, plus one unmatched cluster beside the first
    nan = float("nan")
    d1, d2 = p4(1, np.pi / 2, 0.0)[1:], p4(1, np.pi / 2, np.pi)[1:]
    df = pd.DataFrame(
        {
            "step": [0.0, 0.0, 0.0],
            "number_batch": [0.0, 0.0, 0.0],
            "true_showers_E": [40.0, 45.0, nan],
            "true_pos": [d1, d2, [nan] * 3],
            "calibrated_E": [44.0, 49.5, 4.0],
            "pred_pos_matched": [d1, d2, d1],
        }
    )
    f = tmp_path / "t.pt"
    df.to_pickle(f)
    r = responses([str(f)], "calibrated_E", "pred_pos_matched")
    assert list(r) == [(0, 0.0, 0.0)]
    assert np.allclose(sorted(r[(0, 0.0, 0.0)]), [1.1, 1.2])  # the fake's 4 GeV joins the first jet: 48 / 40
