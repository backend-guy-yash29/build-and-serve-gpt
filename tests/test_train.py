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


def test_parse_setting_converts_numbers():
    from bsgpt.train import parse_setting

    assert parse_setting("hidden_size=256") == ("hidden_size", 256)
    assert parse_setting("dropout=0.1") == ("dropout", 0.1)
    assert parse_setting("impl=torch") == ("impl", "torch")


def test_train_rnn_with_settings_and_grad_clip(tmp_path):
    text = "abcabcabd" * 40
    metrics = train(
        model_name="rnn",
        steps=60,
        eval_every=30,
        eval_iters=3,
        block_size=16,
        lr=0.01,
        text=text,
        out_dir=str(tmp_path),
        device="cpu",
        model_config={"hidden_size": 32, "n_embd": 8, "impl": "torch"},
        grad_clip=1.0,
        run_name="rnn-small",
    )
    assert metrics["model_config"]["block_size"] == 16  # filled in from the training block size
    assert (tmp_path / "rnn-small.pt").exists()
    model, _, _ = load_checkpoint(str(tmp_path / "rnn-small.pt"), device="cpu")
    assert model.block_size == 16


def test_compare_table(tmp_path):
    from bsgpt.compare import load_runs, results_table

    for name, loss in [("a", 2.5), ("b", 2.0)]:
        (tmp_path / f"{name}.metrics.json").write_text(
            json.dumps(
                {"run": name, "model": "m", "parameters": 10, "final_val_loss": loss, "seconds": 1}
            )
        )
    table = results_table(load_runs(str(tmp_path)))
    assert table.index("| a |") < table.index("| b |")  # worst first, best last
