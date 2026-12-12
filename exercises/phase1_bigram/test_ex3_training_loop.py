"""Tests for Exercise 3. Run: uv run pytest exercises/phase1_bigram/test_ex3_training_loop.py -v"""

import math

import torch

from bsgpt.models.bigram import BigramLanguageModel
from exercises._loader import load

ex = load("phase1_bigram", "ex3_training_loop")

V = 15
DATA = torch.arange(1000) % V  # 0, 1, ..., 14, 0, 1, ... : "next = current + 1"


def test_step1_train_returns_one_loss_per_step():
    torch.manual_seed(0)
    losses = ex.train(BigramLanguageModel(V), DATA, steps=10, block_size=8, batch_size=4, lr=0.1)
    assert isinstance(losses, list) and len(losses) == 10
    assert all(isinstance(v, float) for v in losses), "append loss.item(), not the tensor"


def test_step1_train_makes_the_loss_go_down():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    losses = ex.train(BigramLanguageModel(V), DATA, 200, 8, 16, lr=0.1, generator=g)
    assert losses[-1] < losses[0] / 4, f"loss went {losses[0]:.2f} -> {losses[-1]:.2f}"


def test_step1_train_changes_the_weights():
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    before = model.token_embedding_table.weight.detach().clone()
    ex.train(model, DATA, steps=5, block_size=8, batch_size=4, lr=0.1)
    assert not torch.equal(before, model.token_embedding_table.weight), "call optimizer.step()"


def test_step2_estimate_loss_of_untrained_model_is_near_random():
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    with torch.no_grad():
        model.token_embedding_table.weight.zero_()  # all scores equal -> uniform guessing
    loss = ex.estimate_loss(model, DATA, 8, 16, iters=5)
    assert isinstance(loss, float)
    assert math.isclose(loss, math.log(V), rel_tol=1e-4)


def test_step2_estimate_loss_restores_training_mode():
    model = BigramLanguageModel(V)
    model.train()
    ex.estimate_loss(model, DATA, 8, 4, iters=2)
    assert model.training, "call model.train() before returning"


def test_step3_generate_shape():
    model = BigramLanguageModel(V)
    out = ex.generate(model, torch.zeros((2, 3), dtype=torch.long), max_new_tokens=5)
    assert out.shape == (2, 8), "(B, T + max_new_tokens)"


def test_step3_generate_keeps_the_prompt():
    model = BigramLanguageModel(V)
    prompt = torch.tensor([[3, 4, 5]])
    out = ex.generate(model, prompt, max_new_tokens=4)
    assert torch.equal(out[:, :3], prompt)


def test_step3_trained_model_continues_the_pattern():
    torch.manual_seed(0)
    model = BigramLanguageModel(V)
    ex.train(model, DATA, 300, 8, 16, lr=0.1, generator=torch.Generator().manual_seed(0))
    out = ex.generate(model, torch.tensor([[0]]), 10, generator=torch.Generator().manual_seed(0))
    assert out[0].tolist() == list(range(11)), f"expected 0, 1, 2, ..., 10, got {out[0].tolist()}"
