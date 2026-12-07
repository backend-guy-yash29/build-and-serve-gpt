import json

from bsgpt.sample import load_checkpoint
from bsgpt.train import train


def test_train_end_to_end_saves_checkpoint_and_metrics(tmp_path):
    text = "to be or not to be, that is the question.\n" * 50
    metrics = train(
        model_name="bigram",
        steps=200,
        eval_every=100,
        eval_iters=5,
        lr=0.05,
        text=text,
        out_dir=str(tmp_path),
        device="cpu",
    )
    first, last = metrics["history"][0], metrics["history"][-1]
    assert last["train"] < first["train"]

    saved = json.loads((tmp_path / "bigram.metrics.json").read_text())
    assert saved["final_val_loss"] == metrics["final_val_loss"]

    model, tokenizer, _ = load_checkpoint(str(tmp_path / "bigram.pt"), device="cpu")
    assert tokenizer.vocab_size == len(set(text))
    assert not model.training
