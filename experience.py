"""Experience memory (self-improving agent, v6).

Built offline from the logs of ALL earlier runs (logs/<run_id>/task-*.json). For every question it stores
which lookup calls (tool + arguments) gave a real result in the cheapest solved run, step by step, and which
calls returned "not found" or an error. It stores NO tool results and NO answers: an argument value that came
from an earlier step's result is replaced by a placeholder ("<the value found in step 1>"), so the agent still
has to make every call in the current run and take every fact from this run's tool results.

    python experience.py build      # logs -> experience.json, prints the offline check
    python experience.py show "<question>"
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(HERE, "experience.json")
PLACEHOLDER = "<the value found in step {n}>"
PLACEHOLDER_RE = re.compile(r"<the value found in step \d+>")
MAX_FAILED = 6


def _norm_q(q):
    return " ".join(str(q).split())


def _values(v):
    if isinstance(v, list):
        for x in v:
            yield from _values(x)
    elif isinstance(v, (str, int, float)) and not isinstance(v, bool):
        yield str(v)


def _mask(args, question, step_texts):
    """Replace a value that is not in the question but appears in an earlier step's result."""
    q = question.lower()

    def one(v):
        if isinstance(v, list):
            return [one(x) for x in v]
        if not isinstance(v, (str, int, float)) or isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if not s or s in q:
            return v
        for n, text in step_texts:
            if s in text:
                return PLACEHOLDER.format(n=n)
        return v

    return {k: one(v) for k, v in args.items()}


def _key(tool, args):
    return tool + " " + json.dumps(args, sort_keys=True, ensure_ascii=False)  # exact case: it can matter


def build(logs_dir=os.path.join(HERE, "logs")):
    import agent_c  # NOT_FOUND / _is_lookup / _lookup_key: same rules as the agent

    by_q = {}
    for f in sorted(glob.glob(os.path.join(logs_dir, "*", "task-*.json"))):
        if f.endswith(".aborted.json"):
            continue
        d = json.load(open(f, encoding="utf-8"))
        calls = []
        for c in d.get("tool_calls") or []:
            if c.get("status") not in (200, None):
                continue
            text = c["result"] if isinstance(c["result"], str) else json.dumps(c["result"], ensure_ascii=False)
            calls.append({"tool": c["tool"], "args": c["arguments"], "text": text,
                          "lookup": agent_c._is_lookup(c["tool"]),
                          "miss": bool(agent_c.NOT_FOUND.search(text[:300]))})
        by_q.setdefault(_norm_q(d["question"]), []).append(
            {"run": os.path.basename(os.path.dirname(f)), "task": d["task_id"], "success": bool(d.get("success")),
             "calls": calls})

    memory, stats = {}, {"questions": len(by_q), "logs": sum(len(v) for v in by_q.values())}
    for q, logs in by_q.items():
        solved = [lg for lg in logs if lg["success"]]
        if not solved:
            continue
        # cheapest solved run (fewest server calls, then fewest failed lookups)
        best = min(solved, key=lambda lg: (len(lg["calls"]), sum(c["miss"] for c in lg["calls"])))
        steps, step_texts, seen = [], [], set()
        for c in best["calls"]:
            if not c["lookup"] or c["miss"]:
                continue
            k = agent_c._lookup_key(c["tool"], c["args"])
            if k in seen:
                continue
            seen.add(k)
            masked = _mask(c["args"], q, step_texts)
            steps.append({"tool": c["tool"], "args": masked, "raw_key": _key(c["tool"], c["args"]), "failed": []})
            step_texts.append((len(steps), c["text"].lower()))
        if not steps:
            continue
        # every failed lookup of this question in any run, with the same masking
        worked = {_key(s["tool"], s["args"]) for s in steps}
        other_failed = {}
        for lg in logs:
            for c in lg["calls"]:
                if not (c["lookup"] and c["miss"]):
                    continue
                masked = _mask(c["args"], q, step_texts)
                mk = _key(c["tool"], masked)
                if mk in worked:
                    continue
                step_i, step = next(((i, s) for i, s in enumerate(steps, 1) if s["tool"] == c["tool"]), (0, None))
                used = [int(n) for n in re.findall(r"step (\d+)>", mk)]
                if step and any(n >= step_i for n in used):
                    continue  # uses a value from this or a later step: a different step's call
                bucket = step["failed"] if step else other_failed.setdefault(c["tool"], [])
                if all(_key(c["tool"], a) != mk for a in bucket):
                    bucket.append(masked)
        memory[q] = {"steps": [{"tool": s["tool"], "args": s["args"], "failed": s["failed"][:MAX_FAILED]}
                               for s in steps],
                     "other_failed": {t: v[:MAX_FAILED] for t, v in other_failed.items()},
                     "from_run": best["run"], "server_calls_then": len(best["calls"]),
                     "runs_seen": len(logs), "runs_solved": len(solved)}
    return memory, stats, by_q


def check(memory, by_q):
    """Offline check: calls if the memory is followed, and whether the same call gives the same result."""
    min_path = sum(len(m["steps"]) for m in memory.values())
    results, mixed = {}, 0
    for q, logs in by_q.items():
        for lg in logs:
            for c in lg["calls"]:
                results.setdefault(_key(c["tool"], c["args"]), set()).add(c["text"])
    for texts in results.values():
        mixed += len(texts) > 1
    return {"memory_questions": len(memory), "lookups_if_followed": min_path,
            "per_task": {q[:60]: len(m["steps"]) for q, m in memory.items()},
            "distinct_calls": len(results), "calls_with_different_results_across_runs": mixed}


_LOADED = None


def load():
    global _LOADED
    if _LOADED is None:
        _LOADED = json.load(open(MEMORY_FILE, encoding="utf-8")) if os.path.exists(MEMORY_FILE) else {}
    return _LOADED


def _fmt(args):
    return json.dumps(args, ensure_ascii=False)


def hint(question):
    m = load().get(_norm_q(question))
    if not m:
        return ""
    lines = ["[EXPERIENCE MEMORY: earlier runs of this same question. It says which calls worked, not the facts. "
             "Make each call again in this run and take every fact only from this run's tool results. "
             "A <the value found in step N> part means: put there the value that step N returns now."]
    for i, s in enumerate(m["steps"], 1):
        line = f"Step {i}: {s['tool']} {_fmt(s['args'])} gave a real result."
        if s["failed"]:
            line += " These returned not found or an error before: " + "; ".join(_fmt(a) for a in s["failed"]) + "."
        lines.append(line)
    for tool, failed in m["other_failed"].items():
        lines.append(f"{tool} never gave a fact for this question before; tried: "
                     + "; ".join(_fmt(a) for a in failed) + ".")
    lines.append("Then do the text/number steps as usual and answer. If a memory call fails in this run, "
                 "ignore the memory for that step and use the normal search rules.]")
    return "\n".join(lines)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        memory, stats, by_q = build()
        json.dump(memory, open(MEMORY_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        out = check(memory, by_q)
        print({**stats, **{k: v for k, v in out.items() if k != "per_task"}})
    elif cmd == "show":
        print(hint(sys.argv[2]))
