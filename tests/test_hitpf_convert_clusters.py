import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hitpf"))
import convert_clusters as cc  # noqa: E402


def _event():
    # particle 0: pi+ with track 0 and hits 0, 1 (PFO 0); particle 1: photon, hits 2, 3 (PFO 1);
    # particle 2: neutron, hit 4 in the photon's PFO and hit 5 in no PFO. Track 1 belongs to nobody.
    xt = np.zeros((2, 22), np.float32)
    xt[:, 0], xt[:, 1], xt[:, 5], xt[:, 15], xt[:, 16] = 1, [5.0, 1.0], [6.0, 1.5], 3.0, 2.0
    xh = np.zeros((6, 12), np.float32)
    xh[:, 0], xh[:, 5] = 2, [1.0, 3.0, 2.0, 2.0, 4.0, 1.0]
    xh[:, 6:9] = [[2000, 0, 0], [2000, 0, 400], [0, 2000, 0], [0, 2000, 0], [0, 2200, 0], [0, 0, 2500]]
    xh[:, 10] = [1, 2, 1, 1, 2, 2]
    xg = np.zeros((3, 21), np.float32)
    xg[:, 0], xg[:, 2] = [211, 22, 2112], [1, 0, 0]
    xg[:, 3], xg[:, 4], xg[:, 5], xg[:, 8] = [5.0, 4.0, 5.0], 0.0, [0.0, 1.5, 1.6], [6.0, 4.0, 5.1]
    xp = np.zeros((2, 9), np.float32)
    xp[:, 0], xp[:, 1], xp[:, 2], xp[:, 7] = [211, 22], [5.0, 0.0], [0.0, 8.0], [5.5, 8.0]
    yh, yt = np.array([0, 0, 1, 1, 2, 2]), np.array([0, -1])
    return xt, xh, xg, yh, yt, xp, np.array([0, 0, 1, 1, 1, -1]), np.array([0, -1])


def test_clusters_are_the_pfo_hit_groups_with_energy_sums():
    rec, stat = cc.convert_event(*_event())
    xc = rec["X_cluster"]
    assert xc.shape == (2, len(cc.CL)) and rec["cluster_pfo"].tolist() == [0, 1]
    assert xc[:, cc.CL.index("energy")].tolist() == [4.0, 8.0]
    assert xc[:, cc.CL.index("energy_ecal")].tolist() == [1.0, 4.0] and xc[:, cc.CL.index("energy_hcal")].tolist() == [3.0, 4.0]
    assert xc[:, cc.CL.index("num_hits")].tolist() == [2, 3]
    assert np.isclose(xc[0, cc.CL.index("position.z")], 300.0) and np.isclose(xc[1, cc.CL.index("position.y")], 2100.0)
    assert stat["hit_energy_outside_pfos"] == 1.0 and stat["hit_energy"] == 13.0
    assert rec["X_track"][:, cc.TRK.index("chi2")].tolist() == [3.0, 3.0] and rec["X_track"][:, cc.TRK.index("p")].tolist() == [6.0, 1.5]


def test_targets_sit_on_the_track_or_cluster_and_a_second_neutral_is_merged():
    rec, stat = cc.convert_event(*_event())
    yt, yc = rec["ytarget_track"], rec["ytarget_cluster"]
    assert yt[:, 0].tolist() == [211, 0] and np.isclose(yt[0, 6], 6.0)
    # the neutron (more energy) takes the shared cluster, the photon is merged into it; cluster 0 holds only the pion's hits
    assert yc[:, 0].tolist() == [0, 130] and np.isclose(yc[1, 6], 9.1)
    assert stat["targets"] == 3 and stat["targets_merged_or_dropped"] == 1 and abs(stat["target_energy_not_on_an_input"]) < 1e-5
    # Pandora's particles: the charged one on its track, the photon on its cluster
    assert rec["ycand_track"][:, 0].tolist() == [211, 0] and rec["ycand_cluster"][:, 0].tolist() == [0, 22]
    assert np.isclose(rec["ycand_cluster"][1, 6], 8.0) and np.isclose(rec["ycand_cluster"][1, 2], 8.0)


def test_the_five_fold_models_train_on_four_folds_and_test_on_the_fifth():
    import yaml

    models = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "particleflow_spec.yaml"))["models"]
    for k in range(1, 6):
        m = models[f"pyg-cld-zuds-pandora-fold{k}"]
        train = m["train_datasets"]["physical"]["samples"][0]["splits"]
        assert sorted(train + m["test_datasets"][0]["splits"]) == ["1", "2", "3", "4", "5"] and m["test_datasets"][0]["splits"] == [str(k)]
        assert m["validation_datasets"]["physical"]["samples"][0]["splits"] == [f + "v" for f in train]
        assert {x["version"] for x in (m["train_datasets"]["physical"]["samples"][0], m["test_datasets"][0])} == {"1.1.0"}


def test_each_fold_trains_without_its_last_five_files_which_validate(tmp_path):
    from mlpf.heptfds.cld_pf_edm4hep.zuds_pandora_folds import fold_files

    for i in range(60):
        (tmp_path / f"pf_tree_{10000 + i}.parquet").touch()
    for fold in range(5):
        every, train, held = (fold_files(tmp_path, fold, part) for part in ("all", "train", "held_out"))
        assert len(every) == 12 and train == every[:7] and held == every[7:] and not set(train) & set(held)
    assert sorted(f for k in range(5) for f in fold_files(tmp_path, k)) == sorted(tmp_path.glob("*.parquet"))


def test_a_file_with_events_as_fixed_size_lists_converts_event_by_event(tmp_path):
    import json

    import awkward as ak
    import pyarrow as pa
    import pyarrow.parquet as pq

    ev = _event()
    names = ["X_track", "X_hit", "X_gen", "ygen_hit", "ygen_track", "X_pandora", "pfo_calohit", "pfo_track"]
    cols = {}
    for name, x in zip(names, ev):
        v = [x.tolist(), x.tolist()]  # two identical events in one row
        inner = pa.array(v, type=pa.list_(pa.list_(pa.float32())) if x.ndim == 2 else pa.list_(pa.int64()))
        cols[name] = pa.FixedSizeListArray.from_arrays(inner, 2)
    pq.write_table(pa.table(cols), tmp_path / "pf_tree_10002.parquet")
    d = cc.read_events(tmp_path / "pf_tree_10002.parquet")
    assert len(d["X_hit"]) == 2 and np.asarray(d["X_hit"][1]).shape == (6, 12)
    sys.argv = ["x", "--in", str(tmp_path / "pf_tree_10002.parquet"), "--out", str(tmp_path / "o.parquet"), "--stats", str(tmp_path / "s.json")]
    cc.main()
    stat = json.load(open(tmp_path / "s.json"))
    assert stat["events"] == 2 and stat["targets"] == 6
    out = ak.from_parquet(tmp_path / "o.parquet")
    assert out["genmet"].tolist() == [[10002000.0], [10002001.0]] and len(out["X_cluster"][0]) == 2


def test_the_pilot_trains_on_three_folds_and_validates_on_the_fifth():
    import yaml

    m = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "particleflow_spec.yaml"))["models"]["pyg-cld-zuds-pandora-pilot"]
    assert m["train_datasets"]["physical"]["samples"][0]["splits"] == ["2", "3", "4"]
    assert m["validation_datasets"]["physical"]["samples"][0]["splits"] == ["5"]
