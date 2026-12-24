"""CLI: python -m ring_sentinel {experiment,report} (plus sim and features utilities)."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from ring_sentinel import experiment as exp
from ring_sentinel import report
from ring_sentinel.eval import metrics
from ring_sentinel.eval.stress import SCENARIOS
from ring_sentinel.features.temporal_graph import compute_features
from ring_sentinel.models import train
from ring_sentinel.sim.generator import simulate


def run_experiment(seeds: tuple[int, ...], jobs: int, out: Path) -> None:
    t0 = time.perf_counter()
    runs, lat = exp.run_all(seeds, jobs)
    config = {
        "dev_seed": exp.DEV_SEED, "eval_seeds": list(seeds), "events / days": f"{exp.N_EVENTS:,} / {exp.DAYS}",
        "windows (days)": f"warm-up [0,{train.BURN_IN_DAY:g}); backtest train [{train.BURN_IN_DAY:g},{train.SEL_DEPLOY_DAY:g}) "
                          f"labels@{train.SEL_DEPLOY_DAY:g}; val [{train.SEL_DEPLOY_DAY:g},{train.VAL_END_DAY:g}) labels@{train.DEPLOY_DAY:g} "
                          f"(mature); final train [{train.DEPLOY_DAY - train.TRAIN_WINDOW_DAYS:g},{train.DEPLOY_DAY:g}) labels@{train.DEPLOY_DAY:g}; "
                          f"test [{train.DEPLOY_DAY:g},{train.TEST_END_DAY:g}) true labels",
        "LightGBM base params": {k: v for k, v in train.PARAMS.items() if k != "objective"} | {"num_boost_round": train.N_ROUNDS},
        "selection": "max validation PR-AUC over GRID per model; Platt + k on validation",
        "k grid": f"{len(train.K_GRID)} values, geomspace(0.05, 20) plus 1",
        "costs": f"false decline ${metrics.FRICTION_FIXED:g} + {metrics.FRICTION_RATE:g} x amount; approved fraud amount + ${metrics.DISPUTE_FEE:g}",
        "scenarios": ", ".join(SCENARIOS),
        "software": f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, lightgbm {lightgbm.__version__}",
    }
    write_report(runs, lat, config, out)
    print(f"{len(seeds)} seeds in {time.perf_counter() - t0:.0f}s -> {out / 'results.md'}")


def write_report(runs: list[dict], lat: dict, config: dict, out: Path) -> None:
    S = report.aggregate(runs, lat)
    out.mkdir(parents=True, exist_ok=True)
    figs = report.figures(S, out / "figures")
    (out / "results.json").write_text(json.dumps({"config": config, "latency": lat, "summary": S, "runs": runs},
                                                 indent=1, default=str))
    (out / "results.md").write_text(report.markdown(S, figs, config), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(prog="ring_sentinel")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim", help="simulate payment events")
    s.add_argument("--n-events", type=int, default=exp.N_EVENTS)
    s.add_argument("--days", type=int, default=exp.DAYS)
    s.add_argument("--seed", type=int, default=exp.DEV_SEED)
    f = sub.add_parser("features", help="compute point-in-time features")
    for sp in (s, f):
        sp.add_argument("--events", type=Path, default=Path("data/events.parquet"))
    f.add_argument("--features", type=Path, default=Path("data/features.parquet"))
    e = sub.add_parser("experiment", help="multi-seed selection, test, stress, economics, figures")
    e.add_argument("--seeds", type=int, nargs="+", default=list(exp.SEEDS))
    e.add_argument("--jobs", type=int, default=5)
    e.add_argument("--out", type=Path, default=Path("reports"))
    r = sub.add_parser("report", help="re-render figures and results.md from an existing results.json")
    r.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()

    t0 = time.perf_counter()
    if a.cmd == "sim":
        df = simulate(a.n_events, a.days, a.seed)
        a.events.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(a.events)
        print(f"{len(df)} events, fraud rate {df.true_is_fraud.mean():.4f} -> {a.events}")
    elif a.cmd == "features":
        X = compute_features(pd.read_parquet(a.events))
        a.features.parent.mkdir(parents=True, exist_ok=True)
        X.to_parquet(a.features)
        print(f"{X.shape} features -> {a.features}")
    elif a.cmd == "report":
        d = json.loads((a.out / "results.json").read_text())
        write_report(d["runs"], d.get("latency", d["summary"]["latency"]), d["config"], a.out)
    else:
        run_experiment(tuple(a.seeds), a.jobs, a.out)
    print(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
