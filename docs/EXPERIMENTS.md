# Experiments

All runs were made with `run_agent.py`, which never submits, on 2026-12-16 and 2026-12-23 with the same model (OpenRouter,
from `.env`). "Tool calls" are server tool calls (the ranking metric). The cost is the OpenRouter cost
reported for each LLM call. Logs are in `logs/<run_id>/` (not in the repository; examples are in `docs/example_logs/`).

## Summary

| # | Run id | Agent / version | Tasks | Solved | Tool calls | LLM calls | Cost | Submitted |
|---|---|---|---|---|---|---|---|---|
| 1 | `08fe63f0d52e47dbab4c7854e7322be4` | baseline (`agent_baseline.py`) | 1–20 | 0/20 | 68 | 88 | $0.055 | no |
| 2 | `ee2d0fcc11534e6987a68d8028dcdab3` | v1 | 1–20 | 18/20 | 105 | 125 | $0.083 | no |
| 3 | `a225142606a94e6b9af6f5fbb995ad15` | v1 | 100 | **94** | 472 | 572 | $0.37 | yes (first submit) |
| 4 | `d86a397bab644132bcec54d21f1aff72` | v2 (recursion bug) | 100 | 93 | 484 | 580 | $0.36 | no |
| 5 | `10a8650467364215b7849e38979c5dda` | v2 fixed + list rule | 100 | **95** | 489 | 589 | $0.38 | no |
| 6 | `e6a69b779cbb474cb3b30f64e802702a` | v3 | 100 | **97** | 435* | 774 | $0.71 | yes |
| 7 | `04620eff55934d7e8150509e796944b3` | v4 (key rejected from task 038) | 100 | 37 | 123 | 234 | $0.19 | no |
| 8 | `9543add8baa04eae83579ff8ba63834f` | v5 | 100 | **98** | 243 | 582 | $0.44 | yes |
| 9 | `4c2f1796ce0e46a9b5202c9ce7c0319c` | v5b | 100 | **99** | 238 | 568 | $0.38 | yes |
| 10 | `dd43394306904ed09d807dba2afd7b6c` | v5c (reasoning high, 13 tasks hit 429) | 100 | 87 | 221 | 522 | $0.71 | no |
| 11 | `59752cc5f0c4482c8c60e062d7c1e45b` | v5d (reasoning high) | 100 | 98 | 250 | 602 | $0.78 | no |
| 12 | `bc963615be4a4ad19b27050101779a29` | **v6 (experience memory)** | 100 | **100** | **215** | 549 | $0.38 | final |

\* The server counts 435; our log counts 436, because one call was lost in a network drop and never reached the server.

Total spent on runs 1–6: about $1.96; on all 12 runs: about $4.83.

After the v3 submit (2026-12-16): place 7 of 12, 45.88 points (the v1 submit gave 44.29).

## 1. Baseline (tasks 1–20)

- **What:** the starter agent, unchanged (`agent_baseline.py` = `agent.py`).
- **Result:** 0/20. Mostly the answer format: the Russian prompt asked for the answer "in the format of the question", so the model added "?". Also: a skipped hop (004), a guess (006), and giving up after "not found" (008, 009).

## 2–3. v1

- **Changes:** English prompt (facts only from tools, bare-value answers, exact format). One tool call per turn (cut in code). Budget shown after every result. Grandparent paths. "Not found": change one thing at a time and never repeat a call. Tool and HTTP errors are returned to the model as text. Max 20 model calls. `extract_answer` never sends the limit text.
- **20 tasks:** 18/20 (failed 009, 014).
- **100 tasks:** 94/100, 472 calls, $0.37, 0 crashes.
- **Failures (6):** didn't switch to another tool after "not found" (070, 090); stuck on the only tool that fit (014, 026, 097); the date tool quirk ("14 July 1302" → 11) (035).
- Also found: the word "fictional" in the prompt was copied into a parameter.

## 4. v2 with the recursion bug

- **Changes:** prompt without words that could be copied into parameters. Plan first. Parameter rules (example-value style, numeric dates, identifying details into fields, no invented filters, the same plain value for required free text). "Not found" strategy (switch tools after 2, change the approach, no repeats, don't give up with 2 or more calls left). Answer check in code (error text → one retry).
- **Result:** 93/100, 484 calls, $0.36.
- **Fixed vs v1:** 014, 026, 070.
- **Lost:** 008, 009, 027, 097 crashed with `GraphRecursionError`: the extra middleware step plus 10 tool calls went over the old limit of 50 (008 and 027 already had the answer). 037 took a person from a list without checking. 035 and 090 were server tool quirks.
- **Fix:** `recursion_limit: 200`, reproduced and checked offline.

## 5. v2 fixed + list rule

- **Changes:** recursion fix, and a new rule: when a result lists several people, pick only the one the result shows matches the role and gender, otherwise narrow the search.
- **Result:** 95/100, 489 calls, $0.38, 0 crashes. Fixed vs v1: 014, 070, 097.
- **Failures (5):**
  - 037: the list rule worked, but the server pair tool with `ordered: true` gave 12 (graded 6).
  - 039: the server substring tool kept a space ("Greymoor C") although the question said to ignore spaces.
  - 035: date quirk.
  - 090: "Iris bell" as a first name.
  - 026: the search only answers some wordings.
- Four of the five were server string or number tools, so the next step was local tools.

## 6. v3 (submitted)

- **Changes:** 13 local Python tools (`local_tools.py`, free, only for operations with one clear meaning). Free-text search rule (short queries, 1–2 other short forms). Final check before the first answer. `reasoning_effort` setting (left at the default). Max 25 model calls. Runner: network retries and resuming tasks still active on the server.
- **Offline tests before the run:**
  - Local tools vs 314 logged server calls: 306 gave the same value; in the other 8 the server was wrong (local = graded answer).
  - 37 edge cases.
  - A scripted-model test of the full agent flow.
- **Result:** 97/100, 435 calls (server), 137 local calls, $0.71.
- **Fixed vs run 5:** 026, 035, 037, 039, 090. On the 92 tasks both runs solved: 399 calls vs 444.
- **Failures (3):**
  - 019: the model set `case_sensitive: true` itself.
  - 009 and 079: the search didn't use the tool's own field for a detail in the question (`draft_round: 1`, `contribution`). In 009 it then answered a year that no tool had returned.
- **Not done:** a second run to test stability (the user decided to stop at 97 and submit), and testing `reasoning_effort: high`.

## Ideas not tried

- Use options like `case_sensitive` only if the question says so (019).
- If query search finds nothing, put the detail from the question into a field the tool offers (009, 079).
- A check in code that the final answer appears in, or can be derived from, a tool result (009).
- Fewer server calls: the top runs need 174–299 calls; ours needs 435.

## Where the v3 tool calls went (measured from the logs after the quiz)

| Kind of server call | Calls |
|---|---|
| Fact lookups with a result | 236 (≈ 2.4 per task) |
| Fact lookups that gave "not found" / an error | 77 |
| Text/number operations on the server | 121 |
| — of which first/last name extraction (`extract_first_name`, `extract_last_name`, `extract_name_component`) | 61 |

So even with local tools, the model often still used the server tools for name extraction. Making
the local name tool the default (prompt or code) would save up to ~60 calls. Fewer "not found"
lookups (better fields from the first call) would save more.
Failed tasks: 009 (10 calls), 019 (2), 079 (10).

## 7. v4 (stopped by a rejected LLM key)

- **Run:** `04620eff55934d7e8150509e796944b3`, not submitted.
- **Changes:** router (server text/number calls with plain arguments are computed locally), a "not found" note that names the other lookup tool, prompt rules (read the whole result, fill the question's fields in the first call, options only when the question says so, switch tools after the first "not found"), a grounding check in code. The v3 final check is off.
- **Offline checks:** router vs 358 logged calls (340 same; 9 different, all server mistakes; 5 to the server). 27 router edge cases. Grounding check on 3 runs (catches 009 "2002"). Scripted agent flow.
- **Result:** tasks 1–37 all solved. From task 038 on, OpenRouter rejected the key (401 "User not found"), so the run is 37/100.
- **Same 37 tasks vs v3:**

| Tasks 1–37 | v3 | v4 |
|---|---|---|
| Solved | 35 | 37 |
| Server calls | 164 | 122 |
| Cost | $0.27 | $0.19 |

- **Fix:** the runner now stops on a rejected key without finishing the task.

## Analyses for v5 (from the logs, no LLM calls)

- **Which lookup tool first:** no feature of the tools predicts it (tool position 53/46, and 12/12 in grandparent tasks; parameter counts, description length and names are noise; in grandparent questions word overlap with the description was a tie in 24/24 tasks). The very first lookup misses about 21% of the time (100 of 473).
- **Next hop:** after a successful hop, the other lookup tool found the next fact **94%** of the time (382/406), the same tool **21%** (24/116). A first count said 2% (2/85), but the "not found" pattern missed results like "No specific link found" and empty lists; after fixing the pattern it is 21%. So: after a successful hop, start the next hop with the other lookup tool.
- **Name cleanup:** lookups with a title the question doesn't use ("Sir X") worked 0/11; with a leading "the" ("the zoo") 0/22.
- **Free-text queries:** a query equal to the structured field worked 3/3; queries with extra words 4/46.
- **Grandparent in one call:** 44 calls with "grandparent(s)"/"ancestors" in 18 tasks: all failed. Father → father is needed.

## 8. v5 (fewer server calls)

- **Changes:** "next hop" note (start with the other lookup tool), name cleanup (drop titles the question doesn't use, a leading lowercase article), repeat guard (the same lookup again gives the earlier result once for free), people rule (one person in a result → use it; several → pick by role/gender), answer as soon as the chain is done (no double-check calls), more router rules (palindromes, repeated letters, consonants/vowels, sorting, longest word, syllables, name components), a wider "not found" pattern.
- **Result:** 98/100, 243 calls, $0.44.
- **Failures:** 079 (no free-text query worked: only the key term alone ever worked), 100 (the model took side text "Founded in 1961" from a detailed result instead of the founding-date tool).

## 9. v5b

- **Changes:** a query note after a failed multi-word query (send only the key term + the same term in the structured field), "take each fact from the tool made for that step" (side text can be wrong), "don't repeat a detail that has its own field inside a name field", one more neutral option (`normalize_format`).
- **Result:** 99/100, 238 calls, $0.38. Failure: 052 (gave the first letter of the full name instead of the name part).
- **Fix after the run:** a note when a letter tool gets a multi-word name and the question asks for a first or last name.

## 10–11. v5c and v5d (reasoning "high")

- **v5c:** 87/100, 221 calls, $0.71. 13 tasks got HTTP 429 (provider rate limit) and were finished without an answer. On the 87 tasks without 429: high 87/87, 213 calls, $0.67, vs v5b 86/87, 201 calls, $0.33.
- **Runner fix:** 6 client retries; a 429 before any server call waits 60/120/180/240 s and tries again; if it still fails, or if server calls were already made, the run stops without `/finish`, so the task can be solved on resume.
- **v5d:** 98/100, 250 calls, $0.78, no rate-limit stops. Failures: 009 (the brother's draft year is only under NFL; the agent tried basketball/NBA), 097 (the sponsor tool answers only to "game of the week" with NCL in `sport_type`; the agent kept "NCL" in the event name).
- **Conclusion:** "high" costs twice as much and did not solve more tasks. v6 uses medium.

## 12. v6 (self-improving agent: experience memory)

- **Why:** the teacher allowed reusing traces and errors from earlier runs to adapt the next run (self-improving agents). The misses of 009 and 097 came back run after run.
- **Changes:** `experience.py` builds `experience.json` from all 940 task logs: per question and step, which lookup call worked and which returned "not found"/errors. Values from earlier results are masked (`<the value found in step N>`), no results and no answers are stored. The hint is shown under the question; every call is still made in the run. Details: [ARCHITECTURE.md](ARCHITECTURE.md#v6-self-improving-agent-experience-memory).
- **Offline check:** following the memory needs 201 calls (the minimum); only 7 of 1,592 distinct calls ever gave different results across runs.
- **Result:** **100/100, 215 calls, $0.38** (confirmed by the server). 201 calls found facts; the 14 extra were 10 lookups that missed again and 4 server text/number calls. 97 tasks needed no extra call.
