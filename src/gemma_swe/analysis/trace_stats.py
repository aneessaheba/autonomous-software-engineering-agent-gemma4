"""Behavioural statistics from saved traces and patches of a local evaluation run.

``task_results.jsonl`` says whether a task was resolved. The traces and patches
say why: whether the agent edited a file the reference fix edits, how it used
the localization skill, and how many tokens it spent.
"""

from __future__ import annotations

import ast
import json
import re
import statistics
import sys
from pathlib import Path

from gemma_swe.tasks import Task, is_test_path, parse_patch

# Packages some hidden tests import that the competition sandbox does not ship.
MISSING_TEST_MODULES = frozenset({"inline_snapshot", "dirty_equals", "orjson"})
_IMPORT = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", re.MULTILINE)


def missing_test_imports(task: Task, worktree: Path | None) -> set[str]:
    """Missing packages imported by the files the hidden tests live in (static check)."""
    modules: set[str] = set()
    added = "\n".join(
        line[1:]
        for line in task.test_patch.split("\n")
        if line.startswith("+") and not line.startswith("+++")
    )
    modules.update(_IMPORT.findall(added))
    for f in task.test_files:
        path = (worktree / f.path) if worktree else None
        if path is None or not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.add(node.module.split(".")[0])
    return modules & MISSING_TEST_MODULES


def _tool_steps(trace: dict):
    """Yield ``(function_name, arguments, observation_text)`` for each tool call."""
    for step in trace.get("steps") or []:
        calls = step.get("tool_calls") or []
        observation = step.get("observation")
        text = json.dumps(observation) if observation is not None else ""
        for call in calls:
            yield call.get("function_name"), call.get("arguments") or {}, text


def trace_row(run_dir: Path, instance_id: str) -> dict:
    row: dict = {"instance_id": instance_id}
    trace_path = run_dir / "traces" / f"trace_{instance_id}.json"
    if trace_path.is_file():
        trace = json.loads(trace_path.read_text())
        metrics = trace.get("final_metrics") or {}
        row["prompt_tokens"] = metrics.get("total_prompt_tokens") or 0
        row["completion_tokens"] = metrics.get("total_completion_tokens") or 0
        calls = list(_tool_steps(trace))
        skill = [(a, o) for name, a, o in calls if name == "run_skill_script"]
        row["tool_calls_in_trace"] = len(calls)
        row["skill_calls"] = len(skill)
        # Any error counts: missing arguments (INVALID_ARGUMENTS) and misquoted
        # names (SKILL_NOT_FOUND) both mean the script never ran.
        row["skill_calls_rejected"] = sum(1 for _, o in skill if "error_code" in o)
        row["skill_first_action"] = bool(calls) and calls[0][0] == "run_skill_script"
    patch_path = run_dir / "patches" / f"{instance_id}.patch"
    patch = patch_path.read_text(errors="replace") if patch_path.is_file() else ""
    row["patched_files"] = sorted({f.path for f in parse_patch(patch) if not is_test_path(f.path)})
    return row


def analyse(run_dirs: list[Path], tasks: list[Task], worktree_root: Path | None = None) -> dict:
    by_id = {t.instance_id: t for t in tasks}
    rows = []
    for run_dir in run_dirs:
        for line in (run_dir / "task_results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            result = json.loads(line)
            task = by_id[result["instance_id"]]
            row = {**result, **trace_row(run_dir, task.instance_id)}
            gold = set(task.gold_source_paths)
            row["edited_gold_file"] = bool(gold & set(row["patched_files"]))
            tree = (worktree_root / task.instance_id) if worktree_root else None
            row["tests_import_missing"] = sorted(missing_test_imports(task, tree))
            rows.append(row)

    n = len(rows)
    resolved = [r for r in rows if r["resolved"]]
    patched = [r for r in rows if r["patched_files"]]
    on_gold = [r for r in rows if r["edited_gold_file"]]
    clean = [r for r in rows if not r["tests_import_missing"]]
    skill_calls = sum(r.get("skill_calls", 0) for r in rows)
    rejected = sum(r.get("skill_calls_rejected", 0) for r in rows)
    prompt = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
    completion = [r["completion_tokens"] for r in rows if r.get("completion_tokens")]

    def pct(a: int, b: int) -> float:
        return round(100 * a / b, 1) if b else 0.0

    return {
        "n_tasks": n,
        "resolved": len(resolved),
        "tasks_with_source_patch": len(patched),
        "edited_gold_file": len(on_gold),
        "edited_gold_file_pct": pct(len(on_gold), n),
        "resolved_given_gold_file_pct": pct(sum(r["resolved"] for r in on_gold), len(on_gold)),
        "resolved_without_gold_file": sum(1 for r in resolved if not r["edited_gold_file"]),
        "tests_import_missing_module": n - len(clean),
        "resolved_among_flagged": sum(r["resolved"] for r in rows if r["tests_import_missing"]),
        "tasks_without_missing_module": len(clean),
        "resolved_pct_without_missing_module": pct(sum(r["resolved"] for r in clean), len(clean)),
        "skill_tasks": sum(1 for r in rows if r.get("skill_calls")),
        "skill_first_action_tasks": sum(1 for r in rows if r.get("skill_first_action")),
        "skill_calls": skill_calls,
        "skill_calls_rejected": rejected,
        "skill_calls_rejected_pct": pct(rejected, skill_calls),
        "median_prompt_tokens": statistics.median(prompt) if prompt else None,
        "median_completion_tokens": statistics.median(completion) if completion else None,
    }


def main(argv: list[str] | None = None) -> int:
    from gemma_swe.tasks import load_tasks

    argv = sys.argv[1:] if argv is None else argv
    tasks = load_tasks()
    out = {}
    for spec in argv:
        dirs = [Path(d) for d in spec.split("+")]
        out[dirs[0].name + ("+" if len(dirs) > 1 else "")] = analyse(
            dirs, tasks, Path("data/worktrees")
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
