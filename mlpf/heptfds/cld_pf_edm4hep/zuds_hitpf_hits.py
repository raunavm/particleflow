from pathlib import Path

import os
import awkward as ak
import numpy as np
import tensorflow_datasets as tfds

from mlpf.heptfds.colliderml_utils.utils import N_OFFTRACK_FEATURES

NUM_TRAIN_CONFIGS, VALID_FILES = 10, 100

_DESCRIPTION = """
CLD ee -> Z -> uds at 91 GeV from HitPF's sample in the ColliderML identity layout: tracks and one element per calorimeter
hit, with HitPF's particles as gen_target. Files in sorted order: configs 1-10 split the training files evenly except the
last 100, which config v holds for validation. Configs e1-e10 split the evaluation files the same way.
"""


def config_files(path, name):
    files = sorted(Path(path).glob("*.parquet"))
    if name.startswith("e"):
        return files[int(name[1:]) - 1 :: NUM_TRAIN_CONFIGS]
    if name == "v":
        return files[-VALID_FILES:]
    return files[:-VALID_FILES][int(name) - 1 :: NUM_TRAIN_CONFIGS]


def generate_examples(files):
    widths = {
        "X": 17,
        "ytarget": 14,
        "ycand": 14,
        "genjets": 4,
        "targetjets": 4,
        "gen_target": 10,
        "X_time_layer": 2,
        "X_offtrack": N_OFFTRACK_FEATURES,
    }
    for f in files:
        for rec in ak.to_list(ak.from_parquet(f)):
            out = {k: np.asarray(v, np.float32) for k, v in rec.items() if k not in ("event_id", "extras_stored")}
            for k in ("frac_elem", "frac_target", "offtrack_target", "offtrack_own", "gen_target_track"):
                out[k] = np.asarray(rec[k], np.int32)
            for k, w in widths.items():
                out[k] = out[k].reshape(-1, w)
            out["genmet"], out["event_id"], out["extras_stored"] = (
                np.float32(rec["genmet"]),
                np.int64(rec["event_id"]),
                np.int32(rec["extras_stored"]),
            )
            yield int(rec["event_id"]), out


class CldZudsHitpfHitsPf(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.0.0"))
    RELEASE_NOTES = {"1.0.0": "Initial release"}
    MANUAL_DOWNLOAD_INSTRUCTIONS = "Converted files from scripts/hitpf/convert_hits.py in <manual_dir>/zuds_hitpf_hits_train and _eval"
    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name=n) for n in [str(k) for k in range(1, 11)] + ["v"] + [f"e{k}" for k in range(1, 11)]]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super().__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        return tfds.core.DatasetInfo(
            builder=self,
            description=_DESCRIPTION,
            features=tfds.features.FeaturesDict(
                {
                    "X": tfds.features.Tensor(shape=(None, 17), dtype=np.float32),
                    "ytarget": tfds.features.Tensor(shape=(None, 14), dtype=np.float32),
                    "ycand": tfds.features.Tensor(shape=(None, 14), dtype=np.float32),
                    "genmet": tfds.features.Scalar(dtype=np.float32),
                    "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "event_id": tfds.features.Scalar(dtype=np.int64),
                    "gen_target": tfds.features.Tensor(shape=(None, 10), dtype=np.float32),
                    "gen_target_track": tfds.features.Tensor(shape=(None,), dtype=np.int32),
                    "X_time_layer": tfds.features.Tensor(shape=(None, 2), dtype=np.float32),
                    "frac_elem": tfds.features.Tensor(shape=(None,), dtype=np.int32),
                    "frac_target": tfds.features.Tensor(shape=(None,), dtype=np.int32),
                    "frac": tfds.features.Tensor(shape=(None,), dtype=np.float32),
                    "X_offtrack": tfds.features.Tensor(shape=(None, N_OFFTRACK_FEATURES), dtype=np.float32),
                    "offtrack_target": tfds.features.Tensor(shape=(None,), dtype=np.int32),
                    "offtrack_own": tfds.features.Tensor(shape=(None,), dtype=np.int32),
                    "extras_stored": tfds.features.Scalar(dtype=np.int32),
                }
            ),
            supervised_keys=None,
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        name = self.builder_config.name
        sub = "zuds_hitpf_hits_eval" if name.startswith("e") else "zuds_hitpf_hits_train"
        files = config_files(Path(dl_manager.manual_dir) / sub, name)
        return {"train": generate_examples(files), "test": generate_examples(files)}

    def _generate_examples(self, files):
        return generate_examples(files)
