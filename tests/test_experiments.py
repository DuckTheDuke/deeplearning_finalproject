import argparse

from hakka_tones.experiments import planned_runs
from hakka_tones.train import run_name


def test_eighteen_runs_named_like_train_names_them():
    runs = planned_runs()
    assert len(runs) == 18 and len({r["name"] for r in runs}) == 18
    for r in runs:
        args = argparse.Namespace(head=r["head"], seed=r["seed"], train_fraction=r["fraction"])
        assert r["name"] == run_name(args)  # the runner finds results.json where train.py writes it
    assert len(planned_runs("exp1")) == 6 and len(planned_runs("exp3")) == 12
