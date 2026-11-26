import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "hitpf"))
from convert_hits import convert_event, decode_type  # noqa: E402

from mlpf.conf import MLPFConfig  # noqa: E402
from mlpf.model.mlpf import MLPF  # noqa: E402
from mlpf.model.PFDataset import PFBatch, align_particle_numbers, gen_target_to_set  # noqa: E402
from mlpf.model.training import model_step  # noqa: E402

SPEC = str(Path(__file__).resolve().parents[1] / "particleflow_spec.yaml")


def _event():
    # a charged pion with a track and two ECAL hits, a photon with one HCAL hit and one zero-energy hit, one noise hit
    xt = np.zeros((1, 25), np.float32)
    xt[0, [1, 2, 3, 4, 5, 17, 19, 20]] = 5.0, 0.1, 0.0, 1.0, 5.02, 0.1, 1e-4, 1.0
    xt[0, 12:15] = 2150.0, 0.0, 215.0
    xh = np.zeros((5, 12), np.float32)
    xh[:, 5] = 2.0, 1.0, 3.0, 0.0, 0.5
    xh[:, 10] = 1, 1, 2, 2, 1
    xh[:, 11] = 31010, 1010, 41021, 1021, 1010
    xh[:, 2], xh[:, 4] = 0.1, 1.0
    xg = np.zeros((2, 21), np.float32)
    xg[:, 0], xg[:, 2], xg[:, 3], xg[:, 8] = (211, 22), (1, 0), (5.0, 3.0), (5.02, 3.0)
    return xt, xh, xg, np.array([0, 0, 1, 1, -1]), np.array([0])


def test_type_code_gives_calorimeter_and_layer():
    calo, layer = decode_type(np.array([1010, 31010, 41021, 2032]))
    assert calo.tolist() == [1, 1, 2, 3] and layer.tolist() == [0, 3, 4, 0]


def test_record_layout_hosts_and_owners():
    rec = convert_event(*_event(), {1: 40, 2: 44, 3: 14})
    X, y = rec["X"], rec["ytarget"]
    assert len(X) == 5 and X[:, 0].tolist() == [1, 2, 2, 2, 2]  # the zero-energy hit is dropped
    assert X[1:, 10].tolist() == [2.0, 1.0, 0.0, 0.5] and X[1:, 11].tolist() == [0.0, 0.0, 3.0, 0.0]
    assert y[:, 13].tolist() == [1, 1, 1, 2, 0]
    assert y[0, 0] == 1 and y[0, 1] == 1  # the pion on its track as a charged hadron
    assert y[3, 0] == 3 and y[3, 1] == 0 and (y[[1, 2, 4], 0] == 0).all()  # the photon on its only kept hit
    assert rec["gen_target_track"].tolist() == [0, -1] and rec["gen_target"][:, 8].tolist() == [1, 0]
    assert np.allclose(rec["gen_target"][:, 9], [3.0, 3.0])
    assert np.isclose(rec["X_time_layer"][1, 1], 3 / 40 * 48) and np.isclose(rec["X_time_layer"][3, 1], 4 / 44 * 36)
    assert np.isclose(X[0, 14], np.arcsinh(0.1)) and np.isclose(X[0, 16], 1.0)  # entry point from the calorimeter state


def test_loader_needs_no_renumbering():
    rec = convert_event(*_event(), {1: 40, 2: 44, 3: 14})
    before = rec["ytarget"][:, 13].copy()
    align_particle_numbers(rec)
    assert (rec["ytarget"][:, 13] == before).all() and len(gen_target_to_set(rec["gen_target"])) == 2


def test_energy_scale_applies_per_subdetector():
    xt, xh, xg, yh, yt = _event()
    xh[4, 10] = 3  # the noise hit is a yoke hit
    rec = convert_event(xt, xh, xg, yh, yt, {1: 40, 2: 44, 3: 7}, {3: 20.0})
    assert rec["X"][4, 5] == 10.0 and rec["X"][4, 12] == 10.0 and rec["X"][1, 5] == 2.0


def test_builder_configs_split_train_and_validation(tmp_path):
    from mlpf.heptfds.cld_pf_edm4hep.zuds_hitpf_hits import config_files

    for i in range(2000):
        (tmp_path / f"{i:04d}.parquet").touch()
    train = [f for k in range(1, 11) for f in config_files(tmp_path, str(k))]
    valid = config_files(tmp_path, "v")
    assert len(train) == 1900 and len(set(train)) == 1900 and [f.stem for f in valid] == [f"{i:04d}" for i in range(1900, 2000)]
    assert not set(train) & set(valid)


@pytest.mark.parametrize(
    "name",
    [
        "pyg-cld-zuds-hits-set",
        "pyg-cld-zuds-hits-set-b32",
        "pyg-cld-zuds-hits-set-b32-long",
        "pyg-cld-zuds-hits-set-b32-deep",
        "pyg-cld-zuds-hits-set-b32-wide",
    ],
)
def test_cld_configs_build(name):
    config = MLPFConfig.from_spec(SPEC, name, "colliderml")
    assert config.input_dim == 18 and config.model.colliderml_track_entry_from_columns and config.model.colliderml_saturation_gev == (None, None)
    assert config.model.set_decoder.num_slots == 256 and config.gradient_accumulation_steps == 1
    assert config.model.set_decoder.calo_seed_local_max_in_loader == name.endswith(("deep", "wide"))
    MLPF(config)


def test_cld_model_takes_a_cpu_step_on_a_converted_event():
    d = MLPFConfig.from_spec(SPEC, "pyg-cld-zuds-hits-set", "colliderml").model_dump()
    # flash attention has no CPU backend
    d["model"]["attention"] |= {"attention_type": "math", "use_jagged_attention": False}
    torch.manual_seed(0)
    model = MLPF(MLPFConfig.model_validate(d))
    rec = convert_event(*_event(), {1: 40, 2: 44, 3: 14})
    X = torch.as_tensor(np.concatenate([rec["X"], rec["X_time_layer"][:, 1:2]], 1))[None]
    ytarget_set = torch.as_tensor(gen_target_to_set(rec["gen_target"]))[None]
    batch = PFBatch(X=X, ytarget=torch.as_tensor(rec["ytarget"])[None], ytarget_set=ytarget_set, source_id=torch.zeros(1, dtype=torch.long))
    total, _, _, _, _, _ = model_step(batch, model, None, {k: 1.0 for k in ("pt", "eta", "sin_phi", "cos_phi", "energy")})
    assert torch.isfinite(total)
    total.backward()
