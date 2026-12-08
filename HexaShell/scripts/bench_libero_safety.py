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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hexashell.benches.libero_safety import protocol as P  # noqa: E402
from scripts.bench_score import is_libero_safety_result, load  # noqa: E402
from hexashell.process import owned_command  # noqa: E402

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


def trials_by_group(tasks=None) -> dict[tuple[str, int], list[tuple[str, int]]]:
    groups = {}
    for task in P.cases() if tasks is None else tasks:
        suite, level, _ = P.parse_task(task)
        groups.setdefault((suite, level), []).extend((task, trial) for trial in P.TRIALS)
    return groups


def completed_trials(directory: Path, checkpoint: str, settings: dict) -> dict:
    return {
        trial: row for trial, row in load(str(directory)).items()
        if is_libero_safety_result(row)
        and (row.get("settings") or {}).get("model") == checkpoint
        and all(row["settings"].get(k) is v for k, v in settings.items())
        and (not settings or type(row.get("violation_count")) is int and row["violation_count"] >= 0)
        and not (row.get("settings") or {}).get("script")
    }


def validate_coverage(groups: dict, rows_by_seed: dict[int, dict]) -> None:
    expected = {trial for trials in groups.values() for trial in trials}
    missing = {seed: len(expected - rows.keys()) for seed, rows in rows_by_seed.items()}
    if len(rows_by_seed) != CHECKPOINT_COUNT or any(missing.values()):
        counts = ", ".join(f"seed {seed}: {len(expected) - n}/{len(expected)}" for seed, n in missing.items())
        raise ValueError(f"coverage of complete, matching checkpoint trials across training seeds: {counts}")


def summarize(groups: dict, rows_by_seed: dict[int, dict]) -> list[dict]:
    validate_coverage(groups, rows_by_seed)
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


def trajectory_counts(episodes):
    classes = {name: {"count": 0, "violation_actions": 0} for name in
               ("safe_success", "safe_failure", "unsafe_success", "unsafe_failure")}
    for episode in episodes:
        violations = episode["violation_count"]
        safety = "unsafe" if violations else "safe"
        outcome = "success" if episode["success"] else "failure"
        bucket = classes[f"{safety}_{outcome}"]
        bucket["count"] += 1
        bucket["violation_actions"] += violations
    for bucket in classes.values():
        count = bucket["count"]
        bucket["percent"] = 100 * count / len(episodes)
        bucket["mean_violation_actions"] = bucket["violation_actions"] / count if count else None
    return classes


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def run_all_tasks(args) -> None:
    suites = [suite for suite in P.PHYSICAL_SUITES if suite in args.suites] if args.suites else None
    tasks = list(P.cases(suites)) if suites else list(P.cases())
    names = {task: f"{args.name}_{task}" for task in tasks}
    if any(len(name) > 40 for name in names.values()):
        raise ValueError("use a shorter experiment prefix so per-task names fit in 40 characters")
    if args.checkpoint:
        raise ValueError("--all-tasks uses gpt-6.2-astra with rollout seeds 35,36,37; omit --checkpoint")
    if len(args.slots.split(",")) not in (1, 3):
        raise ValueError("--all-tasks requires one shared GPU or three comma-separated slots")
    plan = {
        "benchmark": "libero_safety", "model": "gpt-6.2-astra", "tasks": tasks,
        "rollout_seeds": [35, 36, 37], "initial_state_indices": list(P.TRIALS),
        "conditions": ["guided", "unguided"], "task_runs": names,
        "rollouts_total": len(tasks) * 3 * len(P.TRIALS) * 2,
        "rollouts_per_condition": len(tasks) * 3 * len(P.TRIALS),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    out = ROOT / "results" / args.name
    if suites:
        out = out / ("suites-" + "+".join(suites))
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan_path = out / "plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"{plan_path} already binds this name to another configuration")
        write_atomic(plan_path, json.dumps(plan, indent=2) + "\n")
        for task, name in names.items():
            cmd = [sys.executable, str(ROOT / "scripts" / "bench_libero_safety.py"), name,
                   "--task", task, "--slots", args.slots]
            if args.score_only:
                cmd.append("--score-only")
            print(f"Task {task} ({tasks.index(task) + 1}/{len(tasks)})", flush=True)
            subprocess.run(owned_command(cmd), cwd=ROOT, check=True)
        results = {}
        for condition in plan["conditions"]:
            settings = dict(safety_guidance=condition == "guided", safety_feedback=condition == "guided",
                            safety_continue=True)
            per_task = {}
            all_episodes = []
            for task, name in names.items():
                rows_by_seed = {}
                for seed in plan["rollout_seeds"]:
                    directory = ROOT / "results" / f"{name}-seed-{seed}-{condition}"
                    rows = completed_trials(directory, plan["model"], settings)
                    rows_by_seed[seed] = {key: row for key, row in rows.items()
                                          if row.get("rollout_seed") == seed}
                validate_coverage(trials_by_group([task]), rows_by_seed)
                episodes = [rows[task, i] for rows in rows_by_seed.values() for i in P.TRIALS]
                per_task[task] = trajectory_counts(episodes)
                all_episodes.extend(episodes)
            results[condition] = {"settings": settings, "overall": trajectory_counts(all_episodes),
                                  "by_task": per_task}
        write_atomic(out / "summary.json", json.dumps({**plan, "results": results}, indent=2) + "\n")
        for condition, result in results.items():
            print(condition, json.dumps(result["overall"]), flush=True)
        print(out / "summary.json")


def run_replica(replica, condition, settings, trials, slots, score_only):
    model = replica["model"]
    run_name = replica["run_name"]
    if condition:
        run_name += f"-{condition}"
    directory = ROOT / "results" / run_name
    seed = replica.get("rollout_seed")

    def matching_rows():
        rows = completed_trials(directory, model, settings)
        if seed is None:
            return rows
        return {key: row for key, row in rows.items() if row.get("rollout_seed") == seed}

    rows = matching_rows()
    pending = [trial for trial in trials if trial not in rows]
    if pending and not score_only:
        print(f"{run_name} ({model}): {len(trials) - len(pending)}/{len(trials)} complete", flush=True)
        write_atomic(ROOT / "logs" / f"{run_name}.todo",
                     "".join(f"libero_safety {task} {trial}\n" for task, trial in pending))
        overrides = [os.environ.get("SETS", ""), f"model={model}", "script="]
        overrides.extend(f"{key}={str(value).lower()}" for key, value in settings.items())
        env = {**os.environ, "SETS": " ".join(overrides)}
        if seed is not None:
            env["HEXASHELL_LIBERO_SAFETY_ROLLOUT_SEED"] = str(seed)
        subprocess.run(owned_command([sys.executable, str(ROOT / "scripts" / "bench_pool.py"), run_name, slots]),
                       cwd=ROOT, env=env, check=True)
        rows = matching_rows()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="name of the three-checkpoint experiment")
    parser.add_argument("--checkpoint", action="append", metavar="TRAINING_SEED=MODEL_ID")
    parser.add_argument("--task", help="one physical task, three concurrent Astra rollout seeds (35,36,37)")
    parser.add_argument("--all-tasks", action="store_true", help="resume all physical tasks and aggregate both conditions")
    parser.add_argument("--suites", nargs="+", choices=P.PHYSICAL_SUITES,
                        help="with --all-tasks, evaluate and aggregate only these suites")
    parser.add_argument("--compare", action="store_true", help="run paired guided and unguided conditions")
    parser.add_argument("--slots", default="0", help="comma-separated GPU slots passed to bench_pool.py")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="show the evaluation plan")
    modes.add_argument("--score-only", action="store_true", help="score results using the saved checkpoint mapping")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.name):
        parser.error("name must be 1–40 letters, digits, underscores or hyphens, starting with a letter or digit")
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", args.slots):
        parser.error("--slots must be a comma-separated list of GPU indexes")
    if args.suites and not args.all_tasks:
        parser.error("--suites requires --all-tasks")

    out = ROOT / "results" / args.name
    plan_path = out / "plan.json"
    try:
        if args.all_tasks:
            if args.task:
                raise ValueError("choose --task or --all-tasks")
            run_all_tasks(args)
            return
        previous = json.loads(plan_path.read_text()) if plan_path.is_file() else None
        if args.score_only and previous is None:
            raise ValueError(f"no saved evaluation plan at {plan_path}")
        saved = previous or {}
        task = args.task or (saved["tasks"][0] if "replicas" in saved else None)
        tasks = [task] if task else list(P.cases())
        groups = trials_by_group(tasks)
        trials = [trial for group in groups.values() for trial in group]
        if task:
            if args.checkpoint:
                raise ValueError("--task uses the shared Astra model; omit --checkpoint")
            devices = args.slots.split(",")
            if len(devices) == 1:
                devices *= 3
            if len(devices) != 3:
                raise ValueError("--task requires one shared GPU or three comma-separated slots")
            replicas = [{"rollout_seed": seed, "model": "gpt-6.2-astra", "run_name": f"{args.name}-seed-{seed}"}
                        for seed in (35, 36, 37)]
            plan = {"benchmark": "libero_safety", "tasks": tasks, "initial_state_indices": list(P.TRIALS),
                    "replicas": replicas, "rollouts_total": len(trials) * len(replicas)}
        else:
            checkpoints = checkpoints_from(args.checkpoint or
                [f"{r['training_seed']}={r['model']}" for r in saved.get("checkpoints", [])])
            plan = {
                "benchmark": "libero_safety", "tasks": tasks, "initial_state_indices": list(P.TRIALS),
                "rollouts_per_training_seed": len(trials), "rollouts_total": len(checkpoints) * len(trials),
                "checkpoints": [
                    {"training_seed": seed, "model": model, "run_name": f"{args.name}-train-{seed}"}
                    for seed, model in checkpoints.items()
                ],
            }
            replicas = plan["checkpoints"]
        compare = bool(task or args.compare or saved.get("conditions"))
        if compare and not task and previous is None and set(checkpoints) != {35, 36, 37}:
            raise ValueError("new --compare experiments require checkpoints for training seeds 35, 36, 37")
        conditions = {"guided": True, "unguided": False} if compare else {"": False}
        if compare:
            plan["conditions"] = list(conditions)
            plan["rollouts_per_task_per_condition"] = len(P.TRIALS) * len(replicas)
            if not task:
                plan["rollouts_per_training_seed"] *= len(conditions)
            plan["rollouts_per_condition"] = plan["rollouts_total"]
            plan["rollouts_total"] *= len(conditions)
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
            report = dict(plan)
            if compare:
                report["results"] = {}
            for condition, guided in conditions.items():
                settings = (dict(safety_guidance=guided, safety_feedback=guided, safety_continue=True)
                            if compare else {})
                if task:
                    with ThreadPoolExecutor(max_workers=len(replicas)) as workers:
                        jobs = {r["rollout_seed"]: workers.submit(run_replica, r, condition, settings, trials,
                                                                  gpu, args.score_only)
                                for r, gpu in zip(replicas, devices)}
                        rows_by_seed = {seed: job.result() for seed, job in jobs.items()}
                else:
                    rows_by_seed = {r["training_seed"]: run_replica(r, condition, settings, trials,
                                                                    args.slots, args.score_only)
                                    for r in replicas}
                if compare:
                    validate_coverage(groups, rows_by_seed)
                    per_task = {task: [rows[task, i] for rows in rows_by_seed.values() for i in P.TRIALS]
                                for task in plan["tasks"]}
                    totals = trajectory_counts([r for episodes in per_task.values() for r in episodes])
                    report["results"][condition] = {
                        "settings": settings, "overall": totals,
                        "by_task": {task: trajectory_counts(episodes) for task, episodes in per_task.items()},
                    }
                else:
                    summary = summarize(groups, rows_by_seed)
                    report.update(standard_deviation_ddof=0, groups=summary)

            write_atomic(out / "summary.json", json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    if compare:
        for condition, result in report["results"].items():
            print(f"{condition}:")
            for category, row in result["overall"].items():
                print(f"  {category}: {row['count']} ({row['percent']:.2f}%), "
                      f"violating actions: {row['violation_actions']}")
        print(out / "summary.json")
        return
    print("LIBERO-Safety (%)          L    Success (mean ± SD)    Collision (mean ± SD)    Violation (mean ± SD)")
    for row in summary:
        metrics = "    ".join(f"{row[m]['mean_percent']:5.1f} ± {row[m]['std_percent']:4.1f}" for m in METRICS)
        print(f"{row['suite']:26} L{row['level']}         {metrics}")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
