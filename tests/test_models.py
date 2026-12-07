import math

import pytest
import torch

from bsgpt.models import MODELS, build_model
from bsgpt.sampling import generate

VOCAB = 20


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_shapes(name):
    model = build_model(name, VOCAB)
    idx = torch.randint(VOCAB, (3, 5))
    logits, loss = model(idx)
    assert logits.shape == (3, 5, VOCAB)
    assert loss is None


@pytest.mark.parametrize("name", list(MODELS))
def test_loss_is_finite_and_near_random_guessing_at_start(name):
    torch.manual_seed(0)
    model = build_model(name, VOCAB)
    idx = torch.randint(VOCAB, (8, 16))
    targets = torch.randint(VOCAB, (8, 16))
    _, loss = model(idx, targets)
    assert torch.isfinite(loss)
    # An untrained model should be roughly as good as guessing: loss near ln(VOCAB).
    assert abs(loss.item() - math.log(VOCAB)) < 1.5


@pytest.mark.parametrize("name", list(MODELS))
def test_generate_appends_tokens(name):
    model = build_model(name, VOCAB)
    idx = torch.zeros((2, 1), dtype=torch.long)
    out = generate(model, idx, max_new_tokens=7)
    assert out.shape == (2, 8)
    assert out.min() >= 0 and out.max() < VOCAB


@pytest.mark.parametrize("name", list(MODELS))
def test_model_can_learn_a_simple_pattern(name):
    """Every model must be able to learn 'after a comes b, after b comes c, ...'."""
    torch.manual_seed(0)
    model = build_model(name, VOCAB)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    data = torch.arange(200) % VOCAB
    x, y = data[:-1].view(1, -1), data[1:].view(1, -1)
    for _ in range(100):
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1


def test_generate_rejects_zero_temperature():
    model = build_model("bigram", VOCAB)
    with pytest.raises(ValueError):
        generate(model, torch.zeros((1, 1), dtype=torch.long), 1, temperature=0)


def test_unknown_model_name():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("nope", VOCAB)
