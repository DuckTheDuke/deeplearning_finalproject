"""Run every tagger experiment (18 runs), a few at a time, then summarize them.

  Exp 1  CRF vs softmax head, full training data, seeds 0-2          (6 runs)
  Exp 2  seen vs unseen words: read off the Exp 1 runs              (0 extra runs)
  Exp 3  learning curve: 10% and 30% of training articles, both heads, seeds 0-2  (12 runs)

Each run is `python -m hakka_tones.train` with the locked config (train.py defaults) and writes
checkpoints/<run>/results.json. Runs that already have a results.json are skipped, so after a crash or a
failed run just start the script again. Logs go to checkpoints/logs/<run>.log.

  uv run python -m hakka_tones.experiments                  # all 18 runs, 3 at a time
  uv run python -m hakka_tones.experiments --parallel 2 --wandb
  uv run python -m hakka_tones.experiments --only exp1      # just the 6 full-data runs
  uv run python -m hakka_tones.experiments --summarize      # tables only, writes docs/experiments.md

--summarize also runs paired significance tests (McNemar and paired bootstrap, see evaluate.compare) on
CRF vs softmax for each seed of Exp 1, using each run's test_predictions.json.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from hakka_tones.evaluate import PREDICTIONS_FILE, compare, load_predictions, load_split

SEEDS = (0, 1, 2)
HEADS = ("crf", "softmax")
FRACTIONS = {"exp1": (1.0,), "exp3": (0.1, 0.3)}
STAGGER_SECONDS = 15  # spread out start-up so parallel runs don't hit the MLflow database at the same moment


def run_name(head, fraction, seed):
    return head + ("" if fraction == 1.0 else f"-frac{fraction:g}") + f"-seed{seed}"


def planned_runs(only=None):
    runs = []
    for exp, fractions in FRACTIONS.items():
        if only and exp != only:
            continue
        for fraction in fractions:
            for seed in SEEDS:
                for head in HEADS:
                    runs.append({"head": head, "fraction": fraction, "seed": seed,
                                 "name": run_name(head, fraction, seed)})
    return runs


def command(run, args):
    cmd = [sys.executable, "-m", "hakka_tones.train", "--head", run["head"], "--seed", str(run["seed"]),
           "--train-fraction", str(run["fraction"]), "--out", args.out]
    if args.wandb:
        cmd.append("--wandb")
    return cmd


def launch(runs, args):
    out = Path(args.out)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (out / r["name"] / "results.json").exists()]
    print(f"{len(runs) - len(todo)} of {len(runs)} runs already done; {len(todo)} to go, {args.parallel} at a time")
    running, failed, start = [], [], time.time()
    while todo or running:
        while todo and len(running) < args.parallel:
            run = todo.pop(0)
            log = open(logs / f"{run['name']}.log", "w", encoding="utf-8")
            proc = subprocess.Popen(command(run, args), stdout=log, stderr=subprocess.STDOUT)
            running.append((run, proc, log))
            print(f"[{(time.time() - start) / 60:5.1f} min] started  {run['name']}")
            if todo and len(running) < args.parallel:
                time.sleep(STAGGER_SECONDS)
        time.sleep(5)
        for item in list(running):
            run, proc, log = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            status = "finished" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
            print(f"[{(time.time() - start) / 60:5.1f} min] {status} {run['name']}")
            if proc.returncode != 0:
                failed.append(run["name"])
    if failed:
        print(f"{len(failed)} failed: {', '.join(failed)}. See {logs}; rerun this script to retry them.")
    return failed


def mean_std(values):
    if not values:
        return "–"
    if len(values) == 1:
        return f"{values[0]:.2%}"
    return f"{statistics.mean(values):.2%} ± {statistics.stdev(values):.2%}"


def significance_lines(out, data_dir, fraction=1.0, n_resamples=10_000):
    """Markdown table: CRF vs softmax on the test set, paired by seed (same data order, same test set)."""
    lines = ["## Significance: CRF vs softmax (Exp 1, test set)", "",
             "Paired tests per seed, A = CRF, B = softmax. McNemar counts the syllables (or sentences) only one "
             "head got right; the bootstrap resamples whole test sentences "
             f"({n_resamples:,} resamples) and gives a 95% interval for A - B. Two-sided p-values.", "",
             "| seed | level | CRF | softmax | Δ (95% CI) | bootstrap p | only CRF right | only softmax right "
             "| McNemar exact p |", "|---|---|---|---|---|---|---|---|---|"]
    records, missing = None, []
    for seed in SEEDS:
        dirs = [out / run_name(head, fraction, seed) for head in ("crf", "softmax")]
        if not all((d / PREDICTIONS_FILE).exists() for d in dirs):
            missing.append(seed)
            continue
        if records is None:
            records = load_split(Path(data_dir) / "test.jsonl")
        r = compare(records, *(load_predictions(d) for d in dirs), n_resamples=n_resamples, seed=seed)
        for level, a, b, boot, mc in (("syllable acc", r["acc_a"], r["acc_b"], r["syllable_bootstrap"],
                                       r["syllable_mcnemar"]),
                                      ("sentence exact", r["exact_a"], r["exact_b"], r["sentence_bootstrap"],
                                       r["sentence_mcnemar"])):
            lines.append(f"| {seed} | {level} | {a:.2%} | {b:.2%} | {boot['delta']:+.2%} "
                         f"({boot['ci_low']:+.2%}, {boot['ci_high']:+.2%}) | {boot['p']:.4f} | {mc['only_a']:,} "
                         f"| {mc['only_b']:,} | {mc['p_exact']:.2g} |")
    if missing:
        lines += ["", f"Seeds without {PREDICTIONS_FILE} for both heads (skipped): "
                      + ", ".join(map(str, missing)) + "."]
    lines.append("")
    return lines


def summarize(out_dir, path="docs/experiments.md", data_dir="data/processed"):
    """Mean ± std over seeds of the test metrics, per head and training fraction."""
    out = Path(out_dir)
    metrics = [("acc_all", "all"), ("acc_seen", "seen words"), ("acc_unseen", "unseen words"),
               ("acc_non_template", "non-template"), ("macro_f1", "macro-F1"), ("sentence_exact", "sentence exact")]
    lines = ["# Tagger experiments", "",
             "Test-set metrics, mean ± std over seeds (n = seeds with a finished run). "
             "Generated by `python -m hakka_tones.experiments --summarize`.", ""]
    for exp, fractions in FRACTIONS.items():
        lines += [f"## {'Exp 1 + 2: CRF vs softmax, seen vs unseen' if exp == 'exp1' else 'Exp 3: learning curve'}",
                  "", "| head | train share | n | " + " | ".join(label for _, label in metrics) + " | best epoch |",
                  "|---|---|---|" + "---|" * len(metrics) + "---|"]
        for fraction in fractions:
            for head in HEADS:
                results = [json.loads(p.read_text()) for seed in SEEDS
                           if (p := out / run_name(head, fraction, seed) / "results.json").exists()]
                cells = [mean_std([r["test"][key] for r in results]) for key, _ in metrics]
                epochs = ", ".join(str(r["best_epoch"]) for r in results) or "–"
                lines.append(f"| {head} | {fraction:.0%} | {len(results)} | " + " | ".join(cells) + f" | {epochs} |")
        lines.append("")
    lines += significance_lines(out, data_dir)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parallel", type=int, default=3, help="runs at once (3 suits a 12 GB GPU)")
    parser.add_argument("--only", choices=sorted(FRACTIONS), help="run one experiment's runs only")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--data", default="data/processed", help="for the test set in --summarize")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--summarize", action="store_true", help="skip training, just write the tables")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    args = parser.parse_args()
    runs = planned_runs(args.only)
    if args.dry_run:
        for run in runs:
            print(" ".join(command(run, args)))
        return
    if not args.summarize:
        launch(runs, args)
    summarize(args.out, data_dir=args.data)


if __name__ == "__main__":
    main()
