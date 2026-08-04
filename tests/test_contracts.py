import torch

from dreamzero_inha.action import ActionQuantileNormalizer, zero_pad_action
from dreamzero_inha.native_loss import official_masked_action_mse
from dreamzero_inha.temporal import INHATemporalContract


def test_competition_temporal_contract_and_joint_internal_trajectory():
    contract = INHATemporalContract()
    contract.validate()
    condition = torch.arange(2 * 3 * 1 * 4 * 5).reshape(2, 3, 1, 4, 5)
    targets = torch.arange(2 * 3 * 16 * 4 * 5).reshape(2, 3, 16, 4, 5)
    internal = contract.join_condition_and_targets(condition, targets)
    assert internal.shape == (2, 3, 17, 4, 5)
    assert torch.equal(internal[:, :, :1], condition)
    assert torch.equal(internal[:, :, 1:], targets)
    assert torch.equal(contract.crop_decoded_for_submission(internal), targets)


def test_action_input_shape_and_grouping():
    contract = INHATemporalContract()
    action = torch.zeros(3, 16, 6)
    assert contract.group_actions(action).shape == (3, 2, 8, 6)


def test_official_action_zero_padding_layout():
    action = torch.randn(2, 16, 6)
    padded = zero_pad_action(action)
    assert padded.shape == (2, 16, 32)
    assert torch.equal(padded[..., :6], action)
    assert torch.equal(padded[..., 6:], torch.zeros_like(padded[..., 6:]))


def test_official_action_padding_stays_zero_after_backward():
    action = torch.randn(2, 16, 6, requires_grad=True)
    padded = zero_pad_action(action)
    padded[..., :6].square().mean().backward()
    padded_after_backward = zero_pad_action(action.detach())
    assert torch.all(padded_after_backward[..., 6:] == 0)


def test_official_action_loss_uses_full_32d_denominator():
    prediction = torch.zeros(2, 16, 32)
    target = torch.zeros_like(prediction)
    target[..., :6] = 1
    value = official_masked_action_mse(prediction, target)
    assert torch.equal(value, torch.full_like(value, 6 / 32))


def test_quantile_normalization_bounds_and_round_trip():
    q01 = torch.tensor([-2.0, 1.0, 5.0])
    q99 = torch.tensor([2.0, 3.0, 5.0])
    norm = ActionQuantileNormalizer(q01, q99)
    raw = torch.tensor([[-9.0, 2.0, 5.0], [1.0, 9.0, 5.0]])
    value = norm.normalize(raw)
    assert value.min().item() >= -1.0
    assert value.max().item() <= 1.0
    assert torch.equal(value[:, 2], torch.zeros(2))
    interior = torch.tensor([[0.5, 2.5, 5.0]])
    assert torch.allclose(norm.denormalize(norm.normalize(interior)), interior)


def test_training_inference_action_preprocessing_parity():
    q01 = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    q99 = q01 + 4.0
    raw = torch.randn(16, 6)
    normalizer = ActionQuantileNormalizer(q01, q99)
    train_action = zero_pad_action(normalizer.normalize(raw))
    inference_action = zero_pad_action(normalizer.normalize(raw.clone()))
    torch.testing.assert_close(train_action, inference_action)
    assert torch.all(train_action[..., 6:] == 0)

