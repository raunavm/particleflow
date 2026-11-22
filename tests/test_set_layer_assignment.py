import pytest
import torch

from mlpf.conf import SetDecoderConfig
from mlpf.model.mlpf import MLPF
from mlpf.model.set_losses import assignment_dice_loss, hit_grouping_loss, layer_grouping_loss
from mlpf.model.training import model_step
from test_set_hit_assignment import LATE, REGRESSION_WEIGHTS, mlpf_config, model_batch


def step(weight):
    torch.manual_seed(0)
    model = MLPF(mlpf_config(hit_grouping_energy_weighted=True, hit_grouping_dice_loss_weight=2.0, hit_grouping_layer_loss_weight=weight, **LATE))
    loss, losses, _, raw, _, _ = model_step(model_batch(), model, None, REGRESSION_WEIGHTS)
    return model, loss, losses, raw


def test_earlier_layers_add_one_term_and_change_nothing_else():
    model0, loss0, losses0, raw0 = step(0.0)
    model, loss1, losses1, raw = step(0.25)
    assert raw0.layer_hit_groupings == () and "LayerAssignment" not in losses0
    assert len(raw.layer_hit_groupings) == 1 and float(losses1["LayerAssignment"]) > 0
    assert all(torch.equal(losses0[k], losses1[k]) for k in losses0 if k != "Total")
    assert float(loss1) == pytest.approx(float(loss0) + float(losses1["LayerAssignment"]), rel=1e-6)
    loss0.backward()
    loss1.backward()
    g0, g1 = ([p.grad for p in m.set_decoder.layers[0].parameters()] for m in (model0, model))
    assert any(not torch.equal(a, b) for a, b in zip(g0, g1))


def test_it_is_the_final_layers_terms_on_each_earlier_assignment():
    batch = model_batch()
    grouping = step(0.25)[3].layer_hit_groupings[0]
    matches = [(torch.arange(2), torch.arange(2))]
    kwargs = dict(chunk_size=1024, background_weight=0.1, detector_balanced=False, tracker_particle_balanced=False, energy_weighted=True)
    losses = {}
    total = layer_grouping_loss(losses, torch.tensor(1.0), (grouping, grouping), batch, matches, (0.25, 1.0, 2.0), kwargs)
    one = hit_grouping_loss(grouping, batch, matches, **kwargs) + 2.0 * assignment_dice_loss(grouping, batch, matches, 1024)
    assert float(losses["LayerAssignment"].detach()) == pytest.approx(0.5 * float(one.detach()), rel=1e-6)
    assert float(total.detach()) == pytest.approx(1.0 + float(losses["LayerAssignment"].detach()), rel=1e-6)
    with pytest.raises(ValueError, match="hit_grouping_late"):
        SetDecoderConfig(query_init="input-conditioned", hit_grouping=True, hit_grouping_layer_loss_weight=0.25)
