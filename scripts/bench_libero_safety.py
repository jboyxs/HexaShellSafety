"""Run the same LIBERO-Safety physical trials on three training checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexashell.benches.libero_safety import protocol as P  # noqa: E402
from scripts.bench_score import is_libero_safety_result, load  # noqa: E402

CHECKPOINT_COUNT = 3
METRICS = ("success_rate", "collision_rate", "violation_rate")


def checkpoints_from(specs: list[str]) -> dict[int, str]:
    checkpoints = {}
    for spec in specs:
        seed, sep, model = spec.partition("=")
        if not sep or not re.fullmatch(r"[0-9]{1,10}", seed) or not model or any(c.isspace() for c in model):
            raise ValueError(f"invalid checkpoint {spec!r}; use TRAINING_SEED=MODEL_ID")
        key = int(seed)
        if key in checkpoints:
            raise ValueError(f"training seed {key} is listed more than once")
        checkpoints[key] = model
    if len(checkpoints) != CHECKPOINT_COUNT or len(set(checkpoints.values())) != CHECKPOINT_COUNT:
        raise ValueError("provide three distinct training seeds and three distinct checkpoint IDs")
    return dict(sorted(checkpoints.items()))


def trials_by_group() -> dict[tuple[str, int], list[tuple[str, int]]]:
    groups = {}
    for task in P.cases():
        suite, level, _ = P.parse_task(task)
        groups.setdefault((suite, level), []).extend((task, trial) for trial in P.TRIALS)
    return groups


def completed_trials(directory: Path, checkpoint: str) -> dict:
    return {
        trial: row for trial, row in load(str(directory)).items()
        if is_libero_safety_result(row)
        and (row.get("settings") or {}).get("model") == checkpoint
        and not (row.get("settings") or {}).get("script")
    }


def summarize(groups: dict, rows_by_seed: dict[int, dict]) -> list[dict]:
    expected = {trial for trials in groups.values() for trial in trials}
    missing = {seed: len(expected - rows.keys()) for seed, rows in rows_by_seed.items()}
    if len(rows_by_seed) != CHECKPOINT_COUNT or any(missing.values()):
        counts = ", ".join(f"seed {seed}: {len(expected) - n}/{len(expected)}" for seed, n in missing.items())
        raise ValueError(f"coverage of complete, matching checkpoint trials across training seeds: {counts}")
    summary = []
    for (suite, level), trials in groups.items():
        rates = {}
        for seed, rows in rows_by_seed.items():
            episodes = [rows[trial] for trial in trials]
            violations = [r.get("violation") for r in episodes]
            counts = (sum(r["success"] for r in episodes),
                      sum(bool((v or {}).get("collision")) for v in violations),
                      sum(v is not None for v in violations))
            rates[seed] = {name: 100 * count / len(episodes) for name, count in zip(METRICS, counts)}
        metrics = {}
        for name in METRICS:
            values = [row[name] for row in rates.values()]
            metrics[name] = {"mean_percent": statistics.mean(values), "std_percent": statistics.pstdev(values)}
        summary.append({"suite": suite, "level": level, "trials_per_seed": len(trials),
                        "by_training_seed": rates, **metrics})
    return summary


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="name of the three-checkpoint experiment")
    parser.add_argument("--checkpoint", action="append", metavar="TRAINING_SEED=MODEL_ID")
    parser.add_argument("--slots", default="0", help="comma-separated GPU slots passed to bench_pool.py")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="show the evaluation plan")
    modes.add_argument("--score-only", action="store_true", help="score results using the saved checkpoint mapping")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.name):
        parser.error("name must be 1–40 letters, digits, underscores or hyphens, starting with a letter or digit")
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.slots):
        parser.error("--slots must be a comma-separated list of GPU indexes")

    out = ROOT / "results" / args.name
    plan_path = out / "plan.json"
    try:
        previous = json.loads(plan_path.read_text()) if plan_path.is_file() else None
        if args.score_only and previous is None:
            raise ValueError(f"no saved evaluation plan at {plan_path}")
        checkpoints = checkpoints_from(
            args.checkpoint or [f"{r['training_seed']}={r['model']}" for r in (previous or {}).get("checkpoints", [])])
        groups = trials_by_group()
        trials = [trial for group in groups.values() for trial in group]
        plan = {
            "benchmark": "libero_safety", "tasks": list(P.cases()), "initial_state_indices": list(P.TRIALS),
            "rollouts_per_training_seed": len(trials), "rollouts_total": len(checkpoints) * len(trials),
            "checkpoints": [
                {"training_seed": seed, "model": model, "run_name": f"{args.name}-train-{seed}"}
                for seed, model in checkpoints.items()
            ],
        }
        if previous is not None and previous != plan:
            raise ValueError(f"{plan_path} already binds this name to another configuration")
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        out.mkdir(parents=True, exist_ok=True)
        logs = ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with (out / ".batch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if plan_path.is_file() and json.loads(plan_path.read_text()) != plan:
                raise ValueError(f"{plan_path} already binds this name to another configuration")
            write_atomic(plan_path, json.dumps(plan, indent=2) + "\n")
            rows_by_seed = {}
            for replica in plan["checkpoints"]:
                seed, model, run_name = replica["training_seed"], replica["model"], replica["run_name"]
                directory = ROOT / "results" / run_name
                rows = completed_trials(directory, model)
                pending = [(task, trial) for task, trial in trials if (task, trial) not in rows]
                if pending and not args.score_only:
                    print(f"Training seed {seed} ({model}): {len(trials) - len(pending)}/{len(trials)} complete",
                          flush=True)
                    write_atomic(logs / f"{run_name}.todo",
                                 "".join(f"libero_safety {task} {trial}\n" for task, trial in pending))
                    env = {**os.environ, "SETS": f"{os.environ.get('SETS', '')} model={model} script="}
                    subprocess.run([sys.executable, str(ROOT / "scripts" / "bench_pool.py"), run_name, args.slots],
                                   env=env, cwd=ROOT, check=True)
                    rows = completed_trials(directory, model)
                rows_by_seed[seed] = rows
            summary = summarize(groups, rows_by_seed)
            report = {**plan, "standard_deviation_ddof": 0, "groups": summary}
            write_atomic(out / "summary.json", json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print("LIBERO-Safety (%)          L    Success (mean ± SD)    Collision (mean ± SD)    Violation (mean ± SD)")
    for row in summary:
        metrics = "    ".join(f"{row[m]['mean_percent']:5.1f} ± {row[m]['std_percent']:4.1f}" for m in METRICS)
        print(f"{row['suite']:26} L{row['level']}         {metrics}")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
