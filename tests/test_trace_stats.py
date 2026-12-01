import json

from gemma_swe.analysis.trace_stats import analyse, missing_test_imports, trace_row
from gemma_swe.tasks import Task

GOLD = "--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-a\n+b\n"
TESTS = "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1 +1,2 @@\n import pkg\n+from inline_snapshot import snapshot\n"


def _run(tmp_path, patch, calls):
    run = tmp_path / "run"
    (run / "traces").mkdir(parents=True)
    (run / "patches").mkdir()
    steps = [
        {"tool_calls": [{"function_name": name, "arguments": {}}], "observation": {"content": obs}}
        for name, obs in calls
    ]
    trace = {
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": 90, "total_completion_tokens": 10},
    }
    (run / "traces" / "trace_x_1.json").write_text(json.dumps(trace))
    (run / "patches" / "x_1.patch").write_text(patch)
    (run / "task_results.jsonl").write_text(
        json.dumps({"instance_id": "x_1", "repo": "o/x", "resolved": False}) + "\n"
    )
    return run


def test_trace_row_counts_skill_calls_and_rejections(tmp_path):
    run = _run(
        tmp_path,
        GOLD,
        [
            ("run_skill_script", '{"error_code": "INVALID_ARGUMENTS"}'),
            ("run_skill_script", '{"error_code": "SKILL_NOT_FOUND"}'),
            ("run_skill_script", '{"stdout": "1. pkg/core.py"}'),
            ("read_file", '{"status": "ok"}'),
        ],
    )
    row = trace_row(run, "x_1")
    assert (row["skill_calls"], row["skill_calls_rejected"]) == (3, 2)
    assert row["skill_first_action"] is True
    assert row["patched_files"] == ["pkg/core.py"]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (90, 10)


def test_analyse_flags_gold_file_edits_and_missing_test_modules(tmp_path):
    task = Task("x_1", "o/x", "0" * 40, "issue", patch=GOLD, test_patch=TESTS)
    summary = analyse([_run(tmp_path, GOLD, [("read_file", "{}")])], [task])
    assert summary["edited_gold_file"] == 1
    assert summary["tests_import_missing_module"] == 1
    assert summary["tasks_without_missing_module"] == 0
    assert missing_test_imports(task, None) == {"inline_snapshot"}


def test_wrong_file_is_not_a_gold_edit(tmp_path):
    task = Task("x_1", "o/x", "0" * 40, "issue", patch=GOLD)
    other = GOLD.replace("pkg/core.py", "pkg/other.py")
    assert analyse([_run(tmp_path, other, [])], [task])["edited_gold_file"] == 0
