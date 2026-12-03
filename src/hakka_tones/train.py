"""Train one Tagger configuration, early-stop on validation accuracy, then score the test set once.

Every run logs to MLflow (experiment "tagger"): training loss, per-component gradient norms, validation
metrics each epoch, and final test metrics. The best checkpoint and a results JSON go to --out.

Examples:
  uv run python -m hakka_tones.train --head crf --seed 0
  uv run python -m hakka_tones.train --head softmax --seed 1 --train-fraction 0.3
  uv run python -m hakka_tones.train --head crf --epochs 1 --max-batches 20     # quick smoke test
  uv run python -m hakka_tones.train --head crf --seed 0 --wandb                # also log to W&B
"""
import argparse
import json
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch

from hakka_tones.data import TAGS
from hakka_tones.evaluate import PREDICTIONS_FILE, evaluate, train_word_set
from hakka_tones.loader import get_loaders, ids_to_tags, save_vocabs
from hakka_tones.model import Tagger

GRAD_LOG_EVERY = 50  # steps


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def predict_split(model, loader, device):
    """Predicted tag strings for every sentence, in the split's original order."""
    model.eval()
    preds = [None] * len(loader.dataset)
    for batch in loader:
        for i, tag_ids in zip(batch["index"].tolist(), model.predict(to_device(batch, device))):
            preds[i] = ids_to_tags(tag_ids)
    return preds


def score(model, loader, device, train_words):
    return evaluate(loader.dataset.records, predict_split(model, loader, device), train_words)


def run_group(args):
    """Runs that differ only by seed share a group, so W&B can average them."""
    return args.head + ("" if args.train_fraction == 1.0 else f"-frac{args.train_fraction:g}")


def run_name(args):
    return f"{run_group(args)}-seed{args.seed}"


class Tracker:
    """Sends every metric to MLflow, and to Weights & Biases too when --wandb is on.

    MLflow keeps a separate step counter per metric; W&B needs one, so each log names its x-axis
    ("step" for per-batch metrics, "epoch" for per-epoch ones) and W&B plots against that.
    """

    def __init__(self, args, config):
        mlflow.set_experiment(args.experiment)
        mlflow.start_run(run_name=run_name(args))
        mlflow.log_params(config)
        self.wandb = None
        if args.wandb:
            import wandb
            self.wandb = wandb.init(project=args.wandb_project, name=run_name(args), group=run_group(args),
                                    job_type=args.experiment, config=config)
            for axis, pattern in (("step", "grad_norm/*"), ("epoch", "train_loss"), ("epoch", "epoch_seconds"),
                                  ("epoch", "val_*")):
                self.wandb.define_metric(axis)
                self.wandb.define_metric(pattern, step_metric=axis)

    def log(self, metrics, axis, value):
        mlflow.log_metrics(metrics, step=value)
        if self.wandb:
            self.wandb.log({axis: value, **metrics})

    def summary(self, metrics):
        mlflow.log_metrics(metrics)
        if self.wandb:
            self.wandb.summary.update(metrics)

    def close(self):
        mlflow.end_run()
        if self.wandb:
            self.wandb.finish()


def train(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    loaders, syllable_vocab, char_vocab = get_loaders(args.data, args.batch_size, args.seed, args.train_fraction)
    train_words = train_word_set(loaders["train"].dataset.records)
    model = Tagger(len(syllable_vocab), len(char_vocab), len(TAGS), head=args.head, dropout=args.dropout,
                   word_dropout=args.word_dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out = Path(args.out) / run_name(args)
    out.mkdir(parents=True, exist_ok=True)
    save_vocabs(syllable_vocab, char_vocab, out / "vocab.json")
    counts = model.parameter_counts()
    print(f"{run_name(args)} on {device}: {counts['total']:,} parameters, "
          f"{len(loaders['train'].dataset):,} training sentences")

    tracker = Tracker(args, {**vars(args), "device": str(device), "parameters": counts["total"]})
    try:
        best_acc, best_epoch, step = -1.0, 0, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            start, total_loss, n_batches = time.time(), 0.0, 0
            for batch in loaders["train"]:
                batch = to_device(batch, device)
                loss = model.loss(batch)
                optimizer.zero_grad()
                loss.backward()
                if step % GRAD_LOG_EVERY == 0:
                    tracker.log({f"grad_norm/{k}": v for k, v in model.gradient_norms().items()}, "step", step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1
                step += 1
                if args.max_batches and n_batches >= args.max_batches:
                    break
            seconds = time.time() - start

            val = score(model, loaders["val"], device, train_words)
            tracker.log({"train_loss": total_loss / n_batches, "epoch_seconds": seconds,
                         **{f"val_{k}": v for k, v in val.items()}}, "epoch", epoch)
            print(f"epoch {epoch:2d}  loss {total_loss / n_batches:.4f}  val acc {val['acc_all']:.2%}  "
                  f"unseen {val['acc_unseen']:.2%}  ({seconds:.0f}s)")
            if val["acc_all"] > best_acc:
                best_acc, best_epoch = val["acc_all"], epoch
                torch.save(model.state_dict(), out / "model.pt")
            elif epoch - best_epoch >= args.patience:
                print(f"early stop: no improvement for {args.patience} epochs")
                break

        model.load_state_dict(torch.load(out / "model.pt", map_location=device))
        val = score(model, loaders["val"], device, train_words)
        test_preds = predict_split(model, loaders["test"], device)
        test = evaluate(loaders["test"].dataset.records, test_preds, train_words)
        # kept for the paired significance tests (hakka_tones.evaluate.compare) between runs
        (out / PREDICTIONS_FILE).write_text(json.dumps(test_preds), encoding="utf-8")
        tracker.summary({"best_epoch": best_epoch, **{f"best_val_{k}": v for k, v in val.items()},
                         **{f"test_{k}": v for k, v in test.items()}})
        results = {"run": run_name(args), "args": vars(args), "device": str(device), "best_epoch": best_epoch,
                   "parameter_counts": counts, "val": val, "test": test}
        (out / "results.json").write_text(json.dumps(results, indent=2))
        print(f"best epoch {best_epoch}: val {val['acc_all']:.2%}, test {test['acc_all']:.2%} "
              f"(unseen {test['acc_unseen']:.2%}) -> {out / 'results.json'}")
    finally:
        tracker.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head", choices=["crf", "softmax"], default="crf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--word-dropout", type=float, default=0.0, help="share of syllable ids replaced by <unk>")
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--experiment", default="tagger")
    parser.add_argument("--max-batches", type=int, default=0, help="stop each epoch early (smoke tests)")
    parser.add_argument("--wandb", action="store_true", help="also log to Weights & Biases (run `wandb login` once)")
    parser.add_argument("--wandb-project", default="hakka-tones")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
