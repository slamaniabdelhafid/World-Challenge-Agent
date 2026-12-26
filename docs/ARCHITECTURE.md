# How the agent works

The agent is `agent_c.py` (architecture "C": a ReAct loop with a written plan and checks), with
local tools in `local_tools.py`. Every feature is switched on or off in `config.yaml`, so each version
(v1 … v6) can be run again exactly. The final run is v6: **100/100 solved, 215 tool calls**
(run `bc963615be4a4ad19b27050101779a29`). The step-by-step parts below were written for v3; v4–v6 are
described in [EXPERIMENTS.md](EXPERIMENTS.md) and in the v6 section at the end.

It keeps the starter's interface, `build_agent(model, tools)`, and uses LangChain 1.5 `create_agent`
with middleware. The model is a reasoning model on OpenRouter (set in `.env`).

## One task, step by step

```
question + 3-7 server tools (from POST /runs/{id}/next)
   │
   ▼
system prompt (v3) ── rules: facts only from tools, plan first, how to fill parameters,
   │                  free-text search, finding people, what to do on "not found", answer format
   ▼
model writes a numbered PLAN, then calls ONE tool ──► server tool (counts, max 10)
   ▲                                     └─────────► local_* tool (free, runs in Python)
   │   tool result + "[tool calls used: n/10, left: k]" (+ note about skipped calls)
   └──────────────────────────────────────────────┘
   │
   ▼  model replies without a tool call
AnswerCheck (in code)
   ├─ empty or error text ("not found", "unknown", ...) → send back once: keep searching or best answer
   └─ first real answer → FINAL CHECK message once: chain from tool results? right person?
                          last step done on the exact string? format?  → fix or repeat the answer
   ▼
extract_answer() → bare answer → POST /sessions/{sid}/finish
```

## The parts and why each one is there

| Part | Where | Why we added it |
|---|---|---|
| **English prompt, bare-value answers** | `SYSTEM_PROMPT_V2` | The baseline prompt (Russian, "in the format of the question") made the model add a "?" to its answers, so the baseline solved 0 of 20, mostly because of the format. |
| **Facts only from tools** | prompt, FACTS | The data is fictional, so the model's own knowledge is wrong. We don't use the word "fictional" any more: in v1 the model copied it into a parameter ("Fictional Genealogical Archive"). Words in the prompt end up in the arguments. |
| **Plan first** | `PLAN_TEXT` | The questions are chains of 3–6 hops. Writing the steps first stops the model from skipping a hop (for example taking the father instead of the grandfather) and makes it pick the tool for each step. A grandparent counts as two steps: paternal = father's father, maternal = mother's mother. |
| **One tool call at a time** | `OneToolCallAtATime` middleware | Each step needs the result of the step before, so parallel calls must guess their arguments and waste the budget of 10. OpenRouter doesn't support `parallel_tool_calls` for our model, so we cut extra calls in code and keep only the first. The next result tells the model which calls were NOT run, so it doesn't think they ran. Exception (v3): several *local* calls together are allowed, because they work on values we already have. |
| **Budget shown after every result** | `_wrap_tools` | `[tool calls used: n/10, left: k]` lets the model plan its retries and give an answer before the budget runs out. |
| **Filling parameters** | prompt, HOW TO CALL TOOLS | Use enum values exactly. Copy the style of the examples in the description ("e.g., NFL"). Put identifying details from the question (team, year, round) into the matching field. **Never add filters that aren't in the question**: a wrong filter also gives "not found". |
| **Free-text search rule** (v3) | `SEARCH_TEXT` | Search tools only answered short queries ("<name> founded" worked; "<name> founding year" didn't). So: start short, try 1–2 other short forms, no long sentences. |
| **Checking the person from a list** (v2) | prompt, FINDING PEOPLE | Relationship tools sometimes return mixed lists. In task 037 the agent took "Rita" from a list without checking the role. The rule is to pick only the person the result shows matches (role, gender), and otherwise narrow the search, for example with `gender`. |
| **"Not found" strategy** (v2) | prompt | After at most 2 "not found" from one tool, switch to another tool that can do the step. Otherwise change the approach (remove optional parameters, use another detail from the question), not only the spelling. Never repeat a call, and don't give up while 2 or more calls are left. In v1 the agent often kept retrying the same tool with small changes. |
| **Local Python tools** (v3) | `local_tools.py` | Server string and number tools were sometimes wrong: "Iris bell" as a first name, "Reza" as the last name of "Reza Kalem", subtract giving −4 for 7−3, "14 July 1302" giving digit sum 11, a space kept when the question said to ignore spaces. They also use up the budget. The 13 local tools only cover operations with **one clear meaning** (letters, lengths, counts, reversing, joining, ASCII/binary, digits, arithmetic, prime factors, weekday, two-letter combinations as ordered pairs i<j, plain two-word names). Unclear ones (syllables, vowels, palindromes, sorting, repeated letters, names with more than two words) stay on the server. Tested offline against 314 logged server calls: 306 gave the same value, and in the other 8 the local result was the one the grader accepts. |
| **Answer check in code** (v2) | `AnswerCheck` | A rule in the prompt can be ignored, but code always runs. If the final reply is empty or matches an error pattern ("not found", "unknown", "cannot", ...), the model is sent back once: keep searching if calls are left, otherwise give the best answer from the facts found. Tested on the 94 correct v1 answers: 0 false alarms. |
| **Final check** (v3) | `AnswerCheck`, `FINAL_CHECK_TEXT` | Before the first real answer, one message asks the model to check that every value comes from a tool result, that it picked the right person, that the last step was done on the exact string with the question's options (case, spaces), and the format. If a server result looks wrong, it redoes the step with a local tool. |
| **Limits** | `config.yaml` | 25 model calls per task (local calls and the check need turns), `recursion_limit: 200` (see the bug below). The server budget of 10 is enforced by the server. |
| **Answer extraction** | `extract_answer` | It takes the last AI text without tool calls, and never sends the "Model call limits exceeded" text as an answer. |

## Dev runner (`run_agent.py`)

- It never submits; submitting is done by hand with `submit.py --submit`.
- It logs every task to `logs/<run_id>/` (question, tools, messages, tool calls, answer, cost).
- Tool and HTTP errors go back to the model as text instead of crashing the agent (the baseline crashed on them).
- It retries network errors, and continues a run after a drop.

## What didn't work, and the problems we found

- **Recursion bug (v2):** LangGraph counts *graph steps*, not model calls. The `AnswerCheck` hook adds a step to every turn, so tasks with 10 tool calls hit the old limit of 50 just before the answer (`GraphRecursionError`, 4 tasks lost, 2 of them with the answer already found). Fix: `recursion_limit: 200`. We reproduced the bug offline first.
- **Prompt words copied into arguments:** "fictional" became a `data_source` value. Fix: v2 has no such words.
- **Guessing the grader's meaning:** I first thought "two-letter combinations keeping the order" meant neighbouring pairs. The graded answer showed it means all pairs i<j ("Rita" → 6). The server tool with `ordered: true` gave 12, which was wrong.
- **Network drop during v3:** the runner now retries, and solves again any task still "active" on the server.
- **Still failing in v3:**
  - 019: the model set `case_sensitive: true` itself.
  - 009, 079: the search found nothing because the model varied the query text instead of using the tool's own field (`draft_round`, `contribution`). In 009 it then gave a year that no tool had returned, and the final check didn't catch it. So a check in the prompt is weaker than a check in code.
- **Cost:** v3 costs about twice as much as v2 ($0.71 vs $0.38), because local calls and the final check add model turns (774 vs 589 LLM calls).

## From v1 to v3

| Version | Main idea | Result |
|---|---|---|
| baseline | starter agent | 0/20 (answer format) |
| v1 | English prompt, one tool at a time, budget display, search rules for people, no crashes | 94/100, 472 calls (submitted first) |
| v2 | plan first, parameter rules, "not found" strategy, answer check in code | 93/100 with the recursion bug, 95/100 after the fix + the list rule |
| v3 | local Python tools, free-text search rule, final check | **97/100, 435 calls (submitted)** |

Details and numbers for each run: [EXPERIMENTS.md](EXPERIMENTS.md).

## v6: self-improving agent (experience memory)

**Why.** At first our rule was that every run starts from zero: no facts, answers or traces from old runs. Then the teacher wrote that reusing traces and errors from earlier runs to adapt and improve the next run is allowed. He calls this a *Self-Improving Agent* and linked google-research/harness2, selfrefine.info and an arXiv paper. Our runs had shown that most of the extra server calls are search misses, where a tool returns "not found" for the wrong arguments. The same misses come back run after run (for example 009 and 097 in v5d), so learning from the old logs is the natural next step.

**What is stored** (`experience.py build`, offline and free, written to `experience.json`):
- **The input** is all task logs of all runs (`logs/<run_id>/task-*.json`, 940 logs, 100 questions).
- **The key** is the question text, and inside it the step: step 1, 2, … of the lookup chain, with the tool, what it looks up, and the entity.
- **For each step**, the lookup call (tool + arguments) that gave a real result in the cheapest solved run of that question. Next to it are up to 6 other argument sets that returned "not found" or an error in any run. "Not found" uses the same `NOT_FOUND` rule as the agent. Case is kept exactly, because it can matter: `"game of the week"` worked and `"Game of the Week"` failed.
- **Lookup tools that never gave a fact** for this question, with what was tried.
- **No tool results and no answers.** An argument value that came from an earlier step's result is replaced by `<the value found in step N>`. So the memory says *how* to ask, not *what* the answer is. An offline test checks that known fact values from the results (names, dates) are not in the file.

**How it is used** (`experience_memory: true` in config.yaml):
- The middleware adds the hint for this question under the question text on every model turn. It is only added to the request; the agent state and the logs keep the plain question.
- The hint says that each call must be made again in this run, and that every fact comes only from this run's tool results.
- A call that still contains a placeholder is not sent to the server (no budget used); the model is told to put in the real value from this run.
- If a memory call fails in this run, the model ignores the memory for that step, and the normal v5 rules work as before (switch note, query note, repeat guard, router, grounding check).
- The v5 "next hop: other tool" note is turned off when a memory hint exists, because the memory already names the tool that worked for that step.

**Offline check:**
- If the agent follows the memory, the 100 tasks need 201 server calls. That is the true minimum: 008 and 050 need 2 lookups, which my old count of 199 got wrong. The best old runs of each task used 227 together, and v5b used 238.
- No step needs a server text/number call that the router can't do locally.
- Of 1,592 different calls in the logs, only 7 ever gave different results in different runs, so a call that worked before will very likely work again.
