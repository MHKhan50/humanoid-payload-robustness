"""Entry point used by the Kaggle notebooks: train every (condition, seed), then evaluate on the payload grid."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

from .conditions import TRAIN, eval_grid, split
from .metrics import evaluate


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--conditions", default=",".join(TRAIN))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--hours", type=float, default=11.0, help="total wall-clock budget for training")
    p.add_argument("--out", default="out")
    a = p.parse_args(argv)
    from .train import load_policy, train

    out = pathlib.Path(a.out)
    runs = [(c, int(s)) for s in a.seeds.split(",") for c in a.conditions.split(",")]
    budget = a.hours * 3600 * 0.85 / len(runs)  # keep 15% of the session for evaluation
    rows, logs = [], []
    for cond, seed in runs:
        log = train(a.env, cond, seed, a.steps, out / "models", time_budget_s=budget)
        logs.append(log)
        print(json.dumps(log), flush=True)
        pol = load_policy(str(out / "models" / f"{a.env}_{cond}_s{seed}"))
        for r in evaluate(a.env, pol, eval_grid(), episodes=a.episodes):
            r.update(env=a.env, condition=cond, seed=seed,
                     split=split_from(r))
            rows.append(r)
    with open(out / f"eval_{a.env}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / f"train_{a.env}.json").write_text(json.dumps(logs, indent=2))
    print("done", time.strftime("%H:%M"), len(rows), "episodes")


def split_from(r: dict) -> str:
    from .payload import Payload
    return split(Payload(r["mass_frac"], r["lateral_offset"]))


if __name__ == "__main__":
    main()
