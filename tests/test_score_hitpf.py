import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hitpf"))
from score_hitpf import match, mlpf_event, pandora_event, score_event  # noqa: E402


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
    t, p = score_event(target, labels, [(4, 1, 5.5), (0, 3, 1.0)], xg)
    assert [r["matched"] for r in t] == [True, False] and t[0]["reco_E"] == 5.5 and t[0]["cls"] == 1 and t[1]["cls"] == 3
    assert [r["matched"] for r in p] == [True, False]


def test_pandora_labels_are_pfo_plus_one():
    ev = {
        "pfo_calohit": np.array([0, 0, -1, 1]),
        "pfo_track": np.array([0]),
        "X_pandora": np.array([[211, 0, 0, 0, 0, 0, 0, 9.0], [22, 0, 0, 0, 0, 0, 0, 1.0]]),
    }
    labels, particles = pandora_event(ev)
    assert labels.tolist() == [1, 1, 0, 2, 1] and particles == [(1, 1, 9.0), (2, 3, 1.0)]


def test_mlpf_uses_pfo_labels_track_first_and_splits_have_no_nodes():
    # hits: PFO 3, 3, none, PFO 8; tracks: one in PFO 3, one in no PFO
    ev = {"pfo_calohit": np.array([3, 3, -1, 8]), "pfo_track": np.array([3, -1]), "X_track": np.zeros((2, 32))}
    ev["X_track"][:, 5] = (4.0, 2.0)
    # elements: track (PFO 3), track (alone), cluster PFO 3, cluster PFO 8
    pred = (np.array([1, 1, 2, 2]), np.array([4.0, 2.0, 0, 0]), np.array([1, 0, 2, 0]), np.array([4.1, 0.0, 1.5, 0.0]))
    labels, particles = mlpf_event(ev, pred)
    assert particles == [(4, 1, 4.1), (0, 2, 1.5)]  # the neutral split off PFO 3 has no nodes
    assert labels.tolist() == [4, 4, 0, 0, 4, 0]  # PFO 8 and the lone track predicted nothing: noise
