import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hitpf"))
from score_hitpf import W_TIGHT, kin_match, match, mlpf_event, pandora_event, score_event  # noqa: E402


def test_match_keeps_iou_from_a_quarter_and_ignores_noise():
    target = np.array([1, 1, 1, 1, 2, 2, 0, 0])
    label = np.array([5, 5, 5, 0, 7, 0, 7, 7])  # IoU 3/4 for 5 and 1, 1/4 for 7 and 2
    assert match(target, label) == {5: 1, 7: 2}
    assert match(target, np.array([5, 0, 0, 0, 6, 6, 6, 6])) == {5: 1, 6: 2}  # noise nodes of a label count in the union
    assert match(np.array([2, 2, 2, 2, 2, 0]), np.array([6, 0, 0, 0, 0, 0])) == {}  # IoU 1/5


def test_match_is_one_to_one():
    target = np.array([1, 1, 2, 2])
    assert len(match(target, np.array([3, 3, 3, 3]))) == 1


def test_unmatched_particles_are_fakes_and_targets_without_a_match_are_missed():
    xg = np.zeros((2, 10))
    xg[:, 0], xg[:, 2], xg[:, 8] = (211, 22), (1, 0), (5.0, 2.0)
    target = np.array([1, 1, 1, 2])
    labels = np.array([4, 4, 4, 0])
    t, p = score_event(target, labels, [(4, 1, 5.5, 0.0, 0.0), (0, 3, 1.0, 0.0, 0.0)], xg)
    assert [r["matched"] for r in t] == [True, False] and t[0]["reco_E"] == 5.5 and t[0]["cls"] == 1 and t[1]["cls"] == 3
    assert [r["matched"] for r in p] == [True, False]


def test_pandora_labels_are_pfo_plus_one():
    ev = {
        "pfo_calohit": np.array([0, 0, -1, 1]),
        "pfo_track": np.array([0]),
        "X_pandora": np.array([[211, 9.0, 0, 0, 0, 0, 0, 9.0], [22, 0, 1.0, 0, 0, 0, 0, 1.0]]),
    }
    labels, particles = pandora_event(ev)
    assert labels.tolist() == [1, 1, 0, 2, 1] and particles == [(1, 1, 9.0, 0.0, 0.0), (2, 3, 1.0, 0.0, np.pi / 2)]


def test_mlpf_uses_pfo_labels_track_first_and_splits_have_no_nodes():
    # hits: PFO 3, 3, none, PFO 8; tracks: one in PFO 3, one in no PFO
    ev = {"pfo_calohit": np.array([3, 3, -1, 8]), "pfo_track": np.array([3, -1]), "X_track": np.zeros((2, 32))}
    ev["X_track"][:, 5] = (4.0, 2.0)
    # elements: track (PFO 3), track (alone), cluster PFO 3, cluster PFO 8
    pred = (np.array([1, 1, 2, 2]), np.array([4.0, 2.0, 0, 0]), np.array([1, 0, 2, 0]), np.array([4.1, 0.0, 1.5, 0.0]), np.zeros(4), np.ones(4))
    labels, particles = mlpf_event(ev, pred)
    assert particles == [(4, 1, 4.1, 0.0, 1.0), (0, 2, 1.5, 0.0, 1.0)]  # the neutral split off PFO 3 has no nodes
    assert labels.tolist() == [4, 4, 0, 0, 4, 0]  # PFO 8 and the lone track predicted nothing: noise


def test_particle_on_non_target_nodes_is_a_fake_for_every_method():
    # nodes: target 1 owns two hits and the track; the last two hits belong to no target (a non-target particle's hits)
    xg = np.zeros((1, 10))
    xg[0, [0, 2, 8]] = 211, 1, 5.0
    target = np.array([1, 1, 0, 0, 1])
    ev = {
        "pfo_calohit": np.array([0, 0, 1, 1]),
        "pfo_track": np.array([0]),
        "X_pandora": np.array([[211, 5.0, 0, 0, 0, 0, 0, 5.0], [22, 0, 2.0, 0, 0, 0, 0, 2.0]]),
        "X_track": np.zeros((1, 32)),
    }
    ev["X_track"][0, 5] = 5.0
    pred = (np.array([1, 2, 2]), np.array([5.0, 0, 0]), np.array([1, 0, 3]), np.array([5.0, 0.0, 2.0]), np.zeros(3), np.array([0, 0, np.pi / 2]))
    for labels, particles in (pandora_event(ev), mlpf_event(ev, pred)):
        t, p = score_event(target, labels, particles, xg, {1: 1.04})
        assert [r["matched"] for r in p] == [True, False]
        assert [r["matched_kin"] for r in p] == [True, False] and [r["matched_tight"] for r in p] == [True, False]
        assert t[0]["matched"] and t[0]["matched_kin"] and t[0]["matched_tight"]


def test_kin_match_takes_most_pairs_then_smallest_dr():
    target = np.array([[0.0, 0.0, 10.0], [0.0, 0.08, 10.0]])
    reco = np.array([[0.0, 0.03, 10.0], [0.0, -0.05, 10.0]])
    # the nearest-first choice (particle 0 with target 0) would leave particle 1 unmatched: both pairs are kept instead
    assert kin_match(target, reco, 1.0) == {0: 1, 1: 0}
    assert kin_match(target, reco[:1], 1.0) == {0: 0}
    assert kin_match(target[:1], np.array([[0.0, 0.11, 10.0]]), 1.0) == {}  # dR 0.11


def test_tight_window_is_a_factor_one_and_a_half_for_every_class():
    xg = np.zeros((2, 10))
    xg[:, 0], xg[:, 5], xg[:, 8] = (2112, 22), (0.0, 2.0), (10.0, 10.0)  # a neutral hadron and a photon, phi 0 and 2
    none = np.zeros(0, np.int64)
    w = {2: 1.66, 3: 0.76}
    for e_reco, kin, tight in ((14.9, [True, True], [True, True]), (15.1, [True, True], [False, False]), (6.6, [True, True], [False, False]),
                               (22.0, [True, False], [False, False]), (4.6, [True, False], [False, False]), (53.0, [False, False], [False, False])):  # fmt: skip
        particles = [(0, 2, e_reco, 0.0, 0.0), (0, 3, e_reco, 0.0, 2.0)]
        t, p = score_event(none, none, particles, xg, w)
        assert [r["matched_kin"] for r in t] == kin and [r["matched_tight"] for r in t] == tight, e_reco
        assert [r["matched_kin"] for r in p] == kin and [r["matched_tight"] for r in p] == tight
    assert np.isclose(np.exp(W_TIGHT), 1.5)
