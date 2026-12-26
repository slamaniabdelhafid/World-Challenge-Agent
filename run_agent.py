"""Dev runner: solve N tasks of a run, log everything, and NEVER submit.

Usage:
    .venv/Scripts/python run_agent.py --new --limit 10            # new run, 10 tasks
    .venv/Scripts/python run_agent.py --limit 5                   # continue the run in .run.json
    .venv/Scripts/python run_agent.py --limit 5 --agent agent     # use agent.py instead of agent_baseline.py

FULL_NAME and GROUP are read from .env. The run id is stored in .run.json in the same
format as submit.py, so the final run can be submitted by hand with `submit.py --submit`.
This script has no code path that calls /runs/{id}/submit.
"""

import argparse
import importlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

RUN_FILE = Path(".run.json")
LOG_ROOT = Path("logs")
BUDGET_DETAIL = "Tool budget exhausted; finish the task"
LIMIT_PREFIX = "Model call limits exceeded"


class FatalLLMError(Exception):
    """The LLM key is rejected (401/403): stop the whole run instead of burning the remaining tasks."""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class UsageTracker(BaseCallbackHandler):
    """Collects token usage and cost of every LLM call, including calls in failed runs."""

    def __init__(self, price_in, price_out):
        self.price_in, self.price_out = price_in, price_out
        self.calls = []

    def on_llm_end(self, response, **kwargs):
        usage = (response.llm_output or {}).get("token_usage") or {}
        msg = response.generations[0][0].message if response.generations else None
        meta = getattr(msg, "usage_metadata", None) or {}
        tin = usage.get("prompt_tokens", meta.get("input_tokens", 0)) or 0
        tout = usage.get("completion_tokens", meta.get("output_tokens", 0)) or 0
        cost = usage.get("cost")
        if cost is None:
            cost = tin * self.price_in + tout * self.price_out
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        self.calls.append(
            {"input_tokens": tin, "output_tokens": tout, "reasoning_tokens": reasoning, "cost": cost}
        )

    def totals(self):
        return {
            "llm_calls": len(self.calls),
            "input_tokens": sum(c["input_tokens"] for c in self.calls),
            "output_tokens": sum(c["output_tokens"] for c in self.calls),
            "cost_usd": round(sum(c["cost"] or 0 for c in self.calls), 6),
        }


def model_prices(base_url, api_key, model_name):
    """Per-token prices from OpenRouter /models (fallback if a response has no cost)."""
    try:
        data = httpx.get(
            f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=30
        ).json()["data"]
        p = next(m["pricing"] for m in data if m["id"] == model_name)
        return float(p["prompt"]), float(p["completion"])
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


def make_tools(client, task, calls):
    """Server tools as LangChain tools. Errors are returned to the model, never raised."""

    def make_tool(spec):
        def call(**arguments):
            entry = {"n": len(calls) + 1, "tool": spec["name"], "arguments": arguments, "time": now()}
            calls.append(entry)
            try:
                response = client.post(
                    f"/sessions/{task['session_id']}/call",
                    json={"app": spec["app"], "api": spec["api"], "arguments": arguments},
                )
            except httpx.RequestError as error:
                entry.update(status=None, error=f"{type(error).__name__}: {error}")
                return f"Tool call failed (network error: {type(error).__name__}). Try again."
            entry["status"] = response.status_code
            try:
                body = response.json()
            except ValueError:
                body = {"raw": response.text[:2000]}
            if response.status_code == 409 and body.get("detail") == BUDGET_DETAIL:
                entry["error"] = "budget_exhausted"
                # Same text the baseline client returns, so baseline behaviour is unchanged.
                return "Лимит инструментов исчерпан. Дай итоговый ответ."
            if response.is_error:
                entry["error"] = body
                return f"Tool error HTTP {response.status_code}: {json.dumps(body, ensure_ascii=False)}"
            entry["result"] = body.get("result")
            return body.get("result")

        return StructuredTool.from_function(
            func=call, name=spec["name"], description=spec["description"], args_schema=spec["parameters"]
        )

    return [make_tool(spec) for spec in task["tools"]]


def dump_message(m):
    d = {"type": m.type, "content": m.content}
    for attr in ("tool_calls", "invalid_tool_calls", "tool_call_id", "name", "status"):
        value = getattr(m, attr, None)
        if value:
            d[attr] = value
    if getattr(m, "usage_metadata", None):
        d["usage"] = dict(m.usage_metadata)
    return d


def post_retry(client, path, tries=8, **kwargs):
    """POST that survives short network drops (waits 5, 10, 20 ... s, at most 60 s each)."""
    for attempt in range(tries):
        try:
            return client.post(path, **kwargs)
        except httpx.RequestError as error:
            if attempt == tries - 1:
                raise
            wait = min(5 * 2 ** attempt, 60)
            print(f"  network error on {path.split('/')[-1]} ({type(error).__name__}), retry in {wait}s", flush=True)
            time.sleep(wait)


def next_task(client, run_id):
    for attempt in range(13):
        response = post_retry(client, f"/runs/{run_id}/next")
        if response.status_code != 429 or attempt == 12:
            return response.raise_for_status().json()
        time.sleep(5)


def unfinished_tasks(client, run_id, log_dir):
    """Tasks the server still lists as active (e.g. /finish was lost in a network drop), rebuilt from our logs."""
    tasks = []
    for r in client.get(f"/runs/{run_id}").raise_for_status().json()["results"]:
        f = log_dir / f"{r['task_id']}.json"
        if r["status"] == "active" and f.exists():
            log = json.loads(f.read_text(encoding="utf-8"))
            tasks.append({"task_id": log["task_id"], "session_id": log["session_id"],
                          "instruction": log["question"], "tools": log["tools"]})
    return tasks


def baseline_answer(question, messages):
    """Same rule as submit.py: text of the last message if it is an AI message without tool calls."""
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not last.tool_calls:
        text = last.text.strip()
        return text, ("model_call_limit_message" if text.startswith(LIMIT_PREFIX) else "final_ai_message")
    if isinstance(last, AIMessage):
        return None, "last_message_has_tool_calls"
    return None, "no_final_message"


def solve(client, task, model, build_agent, extract_answer, prices, log_dir, recursion_limit=50):
    calls, tracker = [], UsageTracker(*prices)
    log = {
        "task_id": task["task_id"], "session_id": task["session_id"], "started": now(),
        "question": task["instruction"], "tools": task["tools"], "errors": [],
    }
    state, t0 = None, time.time()
    for attempt in range(5):
        try:
            agent = build_agent(model, make_tools(client, task, calls))
            for state in agent.stream(
                {"messages": [{"role": "user", "content": task["instruction"]}]},
                config={"recursion_limit": recursion_limit, "callbacks": [tracker]},
                stream_mode="values",
            ):
                pass
            break
        except Exception as error:  # noqa: BLE001 - log and still finish the task
            log["errors"].append({"stage": "agent", "type": type(error).__name__,
                                  "message": str(error)[:2000], "traceback": traceback.format_exc()[-4000:]})
            rate_limited = "RateLimit" in type(error).__name__
            # Rate limit (429 upstream) before any server tool call: wait and start the task again (nothing lost).
            if rate_limited and not calls and attempt < 4:
                wait = 60 * (attempt + 1)
                print(f"  {task['task_id']}: LLM rate-limited before any tool call, retry in {wait}s", flush=True)
                time.sleep(wait)
                state = None
                continue
            if rate_limited or "AuthenticationError" in type(error).__name__ or "PermissionDenied" in type(error).__name__:
                # Do not /finish: the task stays active on the server and is solved again when the run continues.
                (log_dir / f"{task['task_id']}.aborted.json").write_text(
                    json.dumps(log, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                raise FatalLLMError(f"{type(error).__name__}: {str(error)[:200]}") from error
            # A dropped connection before any server tool call: start the task again (nothing is lost).
            if "Connection" in type(error).__name__ and not calls and attempt < 4:
                print(f"  {task['task_id']}: connection error before any tool call, retry in 30s", flush=True)
                time.sleep(30)
                state = None
                continue
            break

    messages = (state or {}).get("messages", [])
    try:
        answer, answer_source = extract_answer(task["instruction"], messages)
    except Exception as error:  # noqa: BLE001
        answer, answer_source = None, "extract_answer_error"
        log["errors"].append({"stage": "extract_answer", "type": type(error).__name__, "message": str(error)})

    score = None
    try:
        r = post_retry(client, f"/sessions/{task['session_id']}/finish", json={"answer": answer})
        score = r.json() if r.content else None
        if r.is_error:
            log["errors"].append({"stage": "finish", "status": r.status_code, "body": score})
            score = None
    except Exception as error:  # noqa: BLE001
        log["errors"].append({"stage": "finish", "type": type(error).__name__, "message": str(error)})

    log.update(
        messages=[dump_message(m) for m in messages],
        tool_calls=calls,
        n_tool_calls=len(calls),
        n_tool_calls_counted=sum(1 for c in calls if c.get("error") != "budget_exhausted"),
        n_local_calls=sum(1 for m in messages if m.type == "tool" and (
            str(getattr(m, "name", "")).startswith("local_") or "[computed locally" in str(m.content))),
        final_answer=answer,
        answer_source=answer_source,
        finish_response=score,
        success=bool(score and score.get("success")),
        usage=tracker.totals(),
        llm_calls_detail=tracker.calls,
        duration_s=round(time.time() - t0, 1),
        finished=now(),
    )
    (log_dir / f"{task['task_id']}.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    summary = {k: log[k] for k in ("task_id", "success", "final_answer", "answer_source",
                                   "n_tool_calls", "n_local_calls", "duration_s")}
    summary.update(cost_usd=log["usage"]["cost_usd"], llm_calls=log["usage"]["llm_calls"],
                   errors=len(log["errors"]))
    with (log_dir / "summary.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Dev runner (never submits)")
    parser.add_argument("--new", action="store_true", help="Start a new run (FULL_NAME/GROUP from .env)")
    parser.add_argument("--limit", type=int, required=True, help="How many tasks to solve now")
    parser.add_argument("--run-file", default=".run.json",
                        help="File that stores the run id (default .run.json, the one submit.py reads)")
    parser.add_argument("--agent", default="agent_baseline", help="Module with build_agent(model, tools)")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    load_dotenv()
    url = os.environ["CHALLENGE_URL"].rstrip("/")
    model_url = os.environ["LLM_BASE_URL"].rstrip("/")
    model_name, model_key = os.environ["LLM_MODEL"], os.environ["LLM_API_KEY"]
    agent_module = importlib.import_module(args.agent)
    build_agent = agent_module.build_agent
    extract_answer = getattr(agent_module, "extract_answer", baseline_answer)
    agent_config = getattr(agent_module, "CONFIG", None)
    # Graph steps per task. The baseline used 50; every middleware hook adds steps per model turn.
    recursion_limit = getattr(agent_module, "RECURSION_LIMIT", 50)

    model = ChatOpenAI(model=model_name, base_url=model_url, api_key=model_key,
                       timeout=120, max_retries=6)  # the OpenAI client retries 429/5xx with backoff
    prices = model_prices(model_url, model_key, model_name)

    with httpx.Client(base_url=url, timeout=150,
                      headers={"Authorization": f"Bearer {os.environ['CHALLENGE_KEY']}"}) as client:
        run_file = Path(args.run_file)
        saved = json.loads(run_file.read_text()) if run_file.exists() else {}
        if args.new:
            student = {"full_name": os.environ["FULL_NAME"], "group": os.environ["GROUP"]}
            run_id = client.post("/runs", json=student).raise_for_status().json()["id"]
            if saved:  # keep the previous run id in a backup file (ignored by git: .run.*)
                Path(f".run.{saved['id']}.json").write_text(json.dumps(saved))
            tmp = run_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"url": url, "id": run_id}))
            tmp.replace(run_file)
        else:
            if not saved:
                parser.error("No .run.json yet: use --new")
            if saved["url"] != url:
                parser.error("CHALLENGE_URL changed since this run was created: use --new")
            run_id = saved["id"]
        if client.get(f"/runs/{run_id}").raise_for_status().json().get("submitted_at"):
            parser.error("This run is already submitted: use --new")

        log_dir = LOG_ROOT / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        meta_file = log_dir / "run.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {"run_id": run_id, "sessions": []}
        meta["sessions"].append({"started": now(), "agent": args.agent, "model": model_name,
                                 "limit": args.limit, "config": agent_config})
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"Run {run_id} | agent={args.agent} | logs in {log_dir}", flush=True)

        total_cost, solved = 0.0, 0
        pending = unfinished_tasks(client, run_id, log_dir)
        if pending:
            print("Solving again (still active on the server):", [t["task_id"] for t in pending], flush=True)
        for i in range(args.limit):
            task = pending.pop(0) if pending else next_task(client, run_id)
            if task.get("done"):
                print("All tasks of this run are done. NOT submitted. Run id:", run_id)
                break
            try:
                s = solve(client, task, model, build_agent, extract_answer, prices, log_dir, recursion_limit)
            except FatalLLMError as error:
                print(f"STOPPED at {task['task_id']}: the LLM key was rejected ({error}). The task was NOT finished; "
                      f"fix the key, then continue with: run_agent.py --limit N --agent {args.agent}", flush=True)
                break
            total_cost += s["cost_usd"]
            solved += s["success"]
            print(f"{s['task_id']}: {'SOLVED' if s['success'] else 'failed'} | answer={s['final_answer']!r} "
                  f"| tools={s['n_tool_calls']} | local={s['n_local_calls']} | llm={s['llm_calls']} | ${s['cost_usd']:.4f} "
                  f"| {s['answer_source']}" + (f" | errors={s['errors']}" if s["errors"] else ""), flush=True)
        print(f"Done: {solved} solved this session | cost ${total_cost:.4f} | run {run_id} (not submitted)")


if __name__ == "__main__":
    main()
