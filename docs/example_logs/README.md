# Example task logs

Full logs written by `run_agent.py`, copied from `logs/` (which is not in git). Each file has the question, the
tool schemas the server sent, every model message, every tool call with its arguments and result, the final answer,
the server's verdict, the tool-call count and the token/cost usage.

| File | Agent | What it shows |
|---|---|---|
| `v1_task-020_solved.json` | agent_c v1 | A clean solve: 5 calls, one per step (director → father → first name → first letter → 8-bit binary). |
| `v1_task-018_not_found_then_solved.json` | agent_c v1 | Recovery after "not found": the first tool found nothing, the agent switched tools, then did father → father. The grandfather has a **different surname** (Westbrook), so guessing "Keswick" would have been wrong. |
| `v1_task-009_failed.json` | agent_c v1 | A failure: the brother was found only after adding `draft_round=1`, but the draft lookup never succeeded (the agent used sport names like "Basketball" although the schema says "e.g., NFL, NBA", and never used the team from the question). It used all 10 calls and answered with an error text. |
| `baseline_task-008_failed_gave_up.json` | baseline | The baseline for comparison: it changed several parameters at once, never tried `father`, and answered `Unknown?` with 5 calls left. |

Runs: baseline `08fe63f0d52e47dbab4c7854e7322be4`, agent_c v1 `ee2d0fcc11534e6987a68d8028dcdab3` (neither submitted).
