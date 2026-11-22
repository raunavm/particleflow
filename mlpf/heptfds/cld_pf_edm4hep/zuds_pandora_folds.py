from pathlib import Path

import os
import numpy as np
import tensorflow_datasets as tfds
from mlpf.heptfds.edm4hep_utils.utils_pf import (
    X_FEATURES_CL,
    X_FEATURES_TRK,
    Y_FEATURES,
    generate_examples,
)

NUM_FOLDS = 5

_DESCRIPTION = """
CLD ee -> Z -> uds at 91 GeV, tracks and clusters, where a cluster is the calorimeter hits of one Pandora PFO.
Config k holds the files with sorted index % 5 == k - 1, the same files in train and in test, so a model can
train on four configs and predict the fifth.
"""


def fold_files(path, fold):
    files = sorted(Path(path).glob("*.parquet"))
    assert len(files) >= NUM_FOLDS
    return files[fold::NUM_FOLDS]


class CldEdmZudsPandoraFoldsPf(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version(os.environ.get("TFDS_VERSION", "1.0.0"))
    RELEASE_NOTES = {"1.0.0": "Initial release"}
    MANUAL_DOWNLOAD_INSTRUCTIONS = "Converted files from scripts/hitpf/convert_clusters.py in <manual_dir>/zuds_pandora_clusters"
    BUILDER_CONFIGS = [tfds.core.BuilderConfig(name=str(k)) for k in range(1, NUM_FOLDS + 1)]

    def __init__(self, *args, **kwargs):
        kwargs["file_format"] = tfds.core.FileFormat.ARRAY_RECORD
        super().__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        n = max(len(X_FEATURES_TRK), len(X_FEATURES_CL))
        return tfds.core.DatasetInfo(
            builder=self,
            description=_DESCRIPTION,
            features=tfds.features.FeaturesDict(
                {
                    "X": tfds.features.Tensor(shape=(None, n), dtype=np.float32),
                    "ytarget": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "ycand": tfds.features.Tensor(shape=(None, len(Y_FEATURES)), dtype=np.float32),
                    "genmet": tfds.features.Scalar(dtype=np.float32),
                    "genjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                    "targetjets": tfds.features.Tensor(shape=(None, 4), dtype=np.float32),
                }
            ),
            supervised_keys=None,
            metadata=tfds.core.MetadataDict(x_features_track=X_FEATURES_TRK, x_features_cluster=X_FEATURES_CL, y_features=Y_FEATURES),
        )

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        files = fold_files(Path(dl_manager.manual_dir) / "zuds_pandora_clusters", int(self.builder_config.name) - 1)
        return {"train": generate_examples(files), "test": generate_examples(files)}

    def _generate_examples(self, files):
        return generate_examples(files)
