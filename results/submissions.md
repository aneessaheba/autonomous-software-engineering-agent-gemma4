# Kaggle submission log

One row per submission. The content hash is printed by `gemma-swe package` and
identifies the exact agent config that was scored.

| Date (UTC) | Kaggle ref | Variant | Git commit | Content SHA-256 (first 12) | Public score | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-11-23 | 58763036 | `agents/baseline` | 2b3555a | a1b56cf335a9 | failed | Rejected: run exceeded Kaggle's 12 h limit. Budget was 40 calls / 8 min per task; cut to 30 calls / 4.5 min afterwards |
| 2026-11-27 | 58980966 | `agents/locate` | a1d38d7 | 9d09a8615821 | 0.15 (private 0.12) | Skill variant, Gemma 4 31B, 30 calls / 4.5 min per task; 10 of 43 on local shard 0 |
| 2026-12-01 | 59217877 | `agents/locate-v2-fast` | 914b2fe | b709075f5e69 | 0.12 (private 0.10) | Explicit skill call, exact-name rule, 40 calls / 4.5 min, thinking budget 1,024. Not run locally before submission |

Final standing when the competition closed: public leaderboard score 0.15,
rank 4,582 of 7,238 teams (top score 0.25). `agents/locate-v2`, planned for the
last slot, was never submitted. The short-thinking variant scored below the
original on both leaderboards, so shortening the thinking budget hurt.
