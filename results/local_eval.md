# Local evaluation on all 129 public tasks

Both agent variants run end to end with the official harness on an RTX 5090
(Gemma 4 31B W4A16, vLLM 0.19.1, subprocess sandbox), 25 to 30 November 2026.
Budget: 4.5 minutes and 30 tool calls per task. Each variant ran on the same
129 tasks, in three shards of 43.

The figures were reported from the lab machine. The per-task rows, traces and
patches are in the lab results archive, which is not in this repository.

## Resolution rate

| | `agents/baseline` | `agents/locate` |
| :--- | ---: | ---: |
| Resolved | 31 of 129 (24.0%) | 35 of 129 (27.1%) |
| 95% Wilson interval | 17.5 to 32.1% | 20.2 to 35.4% |
| fastapi (67 tasks) | 15 | 19 |
| rich (48 tasks) | 13 | 13 |
| requests (13 tasks) | 3 | 3 |
| httpx (1 task) | 0 | 0 |

Paired on the 129 shared tasks: 29 are resolved by both variants, the skill
variant resolves 6 the baseline does not, and the baseline resolves 2 the skill
variant does not, a net gain of 4. A two-sided sign test on the 8 discordant
tasks gives p of about 0.29, so the gain is suggestive, not established.

- Skill variant only: `fastapi_14463`, `fastapi_14873`, `fastapi_14986`,
  `fastapi_9753`, `rich_2943`, `rich_3067`
- Baseline only: `rich_3480`, `rich_3676`

On the Kaggle public leaderboard (hidden tasks from private repositories,
scored on 4 x L4 GPUs), `agents/locate` scored 0.15.

## Behaviour

| | `agents/baseline` | `agents/locate` |
| :--- | ---: | ---: |
| Empty patches | 17 | 12 |
| Timeouts at 4.5 minutes | 17 | 15 |
| Used all 30 tool calls | 48 | 44 |
| Median tool calls | 27 | 26 |
| Median task time | 164 s | 174 s |
| 90th percentile task time | 276 s | 276 s |
| Total agent time | 6.14 h | 6.38 h |
| Median tokens per task | about 240k | about 270k |

| Test outcome | `agents/baseline` | `agents/locate` |
| :--- | ---: | ---: |
| Tests passed | 31 | 35 |
| Tests ran and failed | 53 | 52 |
| Tests could not be collected | 37 | 37 |
| Tests not run, killed or timed out | 8 | 5 |

## Use of the localization skill

- Called on 100 of 129 tasks, as the first action on 94.
- 182 `run_skill_script` calls in total: 103 valid, 79 rejected (43%). Nearly
  all rejections omit `skill_name` and `file_path` and pass only `args`.
- A valid call takes about 0.2 seconds and counts against the tool-call budget;
  a rejected call does not.

## Where the agent fails

- **Wrong behaviour (tests ran and failed):** 52 to 53 tasks, the largest class.
- **Tests could not be collected:** 37 tasks per variant, from two causes.
  Some hidden tests import modules the sandbox does not provide
  (`inline_snapshot`, `dirty_equals`, `orjson`, and `annotationlib`, which is
  standard library only from Python 3.14), so no agent can pass them here. In
  the others the agent implemented a new class, constant or script under a
  different name or path from the one the tests import.
- **No edit before the time limit:** most of the empty patches. Long thinking
  turns, up to about 35 seconds each, use up the 4.5 minutes.

## Limits of these numbers

- One run per variant at temperature 0.2; run-to-run variance was not measured.
- The public tasks come from four well-known repositories that the model has
  likely seen in training; the leaderboard's hidden tasks come from private
  repositories, which is one reason the leaderboard score is lower.
- `agents/locate-v2` and `agents/locate-v2-fast` were written from this failure
  analysis but have not been run locally.
