import pytest
import torch

from mlpf.conf import SetDecoderConfig
from mlpf.model.mlpf import MLPF
from mlpf.model.set_losses import track_capture_loss
from test_set_hit_assignment import LATE, REGRESSION_WEIGHTS, grouping_batch, mlpf_config, model_batch


def grouping(hit3_to_track=True):
    # element 0 is a track (pn 1), elements 1-2 hits of pn 1, element 3 a 4 GeV hit of pn 2, element 4 unowned
    keys = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0] if hit3_to_track else [0.0, 1.0], [0.0, 1.0]]])
    slots = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    return keys, slots, torch.tensor([[[-100.0], [-100.0], [-100.0], [-100.0], [100.0]]])


def batch(pu=0.0):
    b = grouping_batch()
    b.ytarget_set[0, 1, 7] = pu
    return b


def test_only_owners_without_a_track_slot_count():
    seeds = torch.tensor([[0, 3]])  # slot 0 on the track, slot 1 on hit 3
    loss, d = track_capture_loss(grouping(), batch(pu=1.0), seeds, chunk_size=2)
    assert float(loss) == pytest.approx(1.0, abs=1e-3)  # only hit 3 counts, and it is in the track slot
    assert float(d["TrackCaptureSoftPUGeV"]) == pytest.approx(4.0, abs=1e-2) and float(d["TrackCaptureSoftHSGeV"]) == pytest.approx(0.0, abs=1e-6)
    assert float(d["TrackCaptureHardGeV"]) == pytest.approx(4.0) and float(d["TrackCaptureHardHSGeV"]) == pytest.approx(0.0)
    loss, d = track_capture_loss(grouping(hit3_to_track=False), batch(), seeds)
    assert float(loss) < 1e-3 and float(d["TrackCaptureHardGeV"]) == 0.0


def test_the_gradient_only_pushes_away_from_track_slots():
    keys, slots, bg = grouping()
    keys = keys.clone().requires_grad_(True)
    loss, _ = track_capture_loss((keys, slots, bg), batch(), torch.tensor([[0, 3]]))
    loss.backward()
    g = keys.grad[0]
    assert torch.all(g[[0, 1, 2, 4]] == 0)
    assert g[3, 0] > 0


def test_with_matches_it_reports_background_and_own_slot_energy():
    seeds = torch.tensor([[0, 3]])
    matches = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
    _, d = track_capture_loss(grouping(hit3_to_track=False), batch(), seeds, matches=matches)
    assert float(d["TrackCaptureOwnSlotHSGeV"]) == pytest.approx(4.0) and float(d["TrackCaptureBgGeV"]) == 0.0
    keys, slots, bg = grouping()
    bg = bg.clone()
    bg[0, 3, 0] = 100.0
    _, d = track_capture_loss((keys, slots, bg), batch(pu=1.0), seeds, matches=matches)
    assert float(d["TrackCaptureBgGeV"]) == pytest.approx(4.0) and float(d["TrackCaptureBgHSGeV"]) == 0.0


def test_the_model_step_reports_it_and_leaves_the_other_terms_unchanged():
    from mlpf.model.training import model_step

    losses = {}
    for weight in (0.0, 1.0):
        torch.manual_seed(0)
        model = MLPF(mlpf_config(hit_grouping_energy_weighted=True, track_capture_loss_weight=weight, **LATE))
        loss, losses[weight], _, _, _, _ = model_step(model_batch(), model, None, REGRESSION_WEIGHTS)
        assert torch.isfinite(loss)
    assert "TrackCapture" not in losses[0.0] and 0 <= float(losses[1.0]["TrackCapture"]) <= 1.0
    assert "TrackCaptureOwnSlotHSGeV" in losses[1.0]
    assert float(losses[1.0]["HitGrouping"]) == pytest.approx(float(losses[0.0]["HitGrouping"]), rel=1e-6)
    with pytest.raises(ValueError, match="require hit_grouping"):
        SetDecoderConfig(track_capture_loss_weight=1.0)
