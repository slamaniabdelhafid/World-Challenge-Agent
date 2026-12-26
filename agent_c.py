"""Agent C: ReAct loop with a written plan and checks (architecture C). Versions are set in config.yaml.

Version 4 (prompt_version: 4, router, switch_hint, grounding_check):
- Router (router.py): a server text/number tool call whose arguments are plain is computed locally
  (checked offline against all logged server results). No server call is used.
- "Not found" note in code: names the other lookup tool(s); in our logs the other tool found the fact
  83% of the time, retrying the same tool 18%. "Unknown" counts as not found.
- Prompt: read the whole result before calling again; fill the fields the question gives in the first
  call; options like case_sensitive only when the question says so.
- Grounding check in code: the final answer must appear in a tool result, otherwise the model is sent
  back once to find or compute it with a tool. Replaces the v3 final check (final_check: false), which
  changed only 4 answers in v3 but made 26 extra server calls.

Version 3 (local_tools, search_rule, final_check, reasoning_effort):
- Local Python tools (local_tools.py) for text and number steps with one clear meaning. They do not use the
  server budget. Facts still come only from the server tools.
- Search rule for free-text query fields: short queries, then 1-2 other short forms.
- FinalCheck: before the first final answer the model checks the chain and the last operation once.
- reasoning_effort: optional, sent as a model setting (null = provider default).

Version 2 (prompt_version: 2, plan_first, answer_check):
- New prompt without words the model could copy into parameters (no "fictional").
- Plan first: numbered steps before the first tool call.
- Rules: copy the style of example values, numeric dates, use identifying details from the question,
  never invent filters, switch tools after 2 "not found", change the approach instead of the spelling.
- AnswerCheck: an empty or error-text final reply sends the model back once.

Version 1: improved ReAct loop.

What changed compared to agent_baseline.py:
- English system prompt: tools only (fictional facts), search rules from task-008, bare-value answers.
- One tool call per model turn (extra parallel calls are cut in code; see config.yaml).
- After every tool result the model sees how many server tool calls are used and left.
- Higher LLM-call limit (config.yaml: max_model_calls).
- extract_answer(): the runner uses it instead of the baseline logic; a "limit exceeded" text is never sent as an answer.

Interface is the same as agent.py: build_agent(model, tools).
"""

import json
import re
from pathlib import Path

import yaml
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

import experience
import router
from local_tools import make_local_tools

CONFIG = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
# LangGraph steps per task (the runner reads this). Model calls and tool calls are limited separately,
# so this is only a safety net; it must be high enough for 10 tool calls plus all middleware steps.
RECURSION_LIMIT = CONFIG.get("recursion_limit", 200)

# Text the runner/submit.py returns when the server says the budget is used up.
BUDGET_TEXT_RU = "Лимит инструментов исчерпан. Дай итоговый ответ."
LIMIT_PREFIX = "Model call limits exceeded"

SYSTEM_PROMPT_V1 = """You answer multi-step questions by calling the tools you are given.

FACTS
- All people, works, places and dates in these questions are fictional. Your own knowledge is wrong for them.
- Every fact you use must come from a tool result in this conversation. Never guess or assume a fact
  (for example, do not assume a father has the same surname as his child).

HOW TO CALL TOOLS
- Call exactly one tool at a time and wait for its result. A later step needs the earlier result.
- Read each tool's JSON schema. For parameters with an "enum", use one of the listed values exactly.
- Fill every required parameter. Leave optional parameters out unless the question needs them.
  Never send empty values like "" or {}.
- You have a budget of {budget} tool calls for this task. After every result you see how many are left.

FINDING PEOPLE
- Use the most specific relationship value the enum offers: "father" rather than "parent",
  "spouse"/"husband"/"wife" as the question says.
- Grandparents: paternal grandfather = father of the father; paternal grandmother = mother of the father;
  maternal grandfather = father of the mother; maternal grandmother = mother of the mother.
  If a tool offers "grandparent" or similar, prefer the two-step path, because "grandparent" does not say which side.
- If a result is "not found" or empty:
  1. change ONE thing at a time (first the relationship value, then the name spelling, then a different tool
     with similar fields), and
  2. never repeat a call you already made with the same arguments.
- Do not give up while 2 or more tool calls are left.

FINAL ANSWER
{answer_now}- When you have the result, reply with ONLY the answer value: no sentence, no explanation,
  no quotes, no question mark, no trailing period.
- Follow exactly the format the question asks for (for example lowercase letters, an 8-bit binary string,
  an English weekday name). Write numbers as digits, for example 3, not "three".
"""


SYSTEM_PROMPT_V2 = """You answer multi-step questions by calling the tools you are given.

FACTS
- Use only information that appears in tool results in this conversation. Your own knowledge about
  people, works, places or dates does not apply to these questions.
- Never assume a fact that no tool returned (for example, that a father has the same surname as his child).
{plan}{local}
HOW TO CALL TOOLS
- Call exactly one tool at a time and wait for its result. A later step needs the earlier result.
- For parameters with an "enum", use one of the listed values exactly.
- If a parameter's description shows example values, write your value in the same style as those examples.
- Write dates in numeric form (digits for day, month and year) when the tool's description allows it.
- Put details from the question that identify the entity (a team, a year, a round, a place, a title)
  into the matching parameters. Never add filters or details that are not in the question.
- Fill every required parameter. Leave optional parameters out unless the question gives their value.
  Never send empty values like "" or {{}}.
- A required free-text parameter with no obvious value: copy the style of the description's examples
  if it has any, otherwise use one short plain value, and keep that same value on every retry.
- You have a budget of {budget} server tool calls for this task. After every result you see how many are left.
{v4}{search}
FINDING PEOPLE
- Use the most specific relationship value the enum offers: "father" rather than "parent",
  "spouse"/"husband"/"wife" as the question says.
- Grandparents: paternal grandfather = father of the father; paternal grandmother = mother of the father;
  maternal grandfather = father of the mother; maternal grandmother = mother of the mother.
  If a tool offers "grandparent" or similar, prefer the two-step path, because "grandparent" does not say which side.
{people_rule}
WHEN A RESULT IS "NOT FOUND", "UNKNOWN", AN ERROR OR EMPTY
1. {switch_rule}
2. Otherwise change the approach, not only the spelling: remove optional parameters, use a different
   identifying detail from the question, or look up a different link of the chain.
3. Never repeat a call you already made with the same arguments.
4. Do not give up while 2 or more tool calls are left.

FINAL ANSWER
{answer_now}- When you have the result, reply with ONLY the answer value: no sentence, no explanation,
  no quotes, no question mark, no trailing period.
- Follow exactly the format the question asks for (for example lowercase letters, an 8-bit binary string,
  an English weekday name). Write numbers as digits, for example 3, not "three".
- Never answer with an error message, "not found" or "unknown". If you could not find everything,
  give the best answer you can derive from the facts in the tool results.
"""

PLAN_TEXT = """
PLAN FIRST
- Before your first tool call, write a short numbered plan: one line per step, saying which fact you need
  and which tool you will use. A grandparent counts as two steps. Then follow the plan, one tool call per step.
- If a step fails or a result surprises you, change the plan instead of repeating the same step.
"""

V4_TEXT = """- Read the WHOLE result of every call. Take each fact of the chain from the tool made for that step. Side text
  in a result (history, notes, contact, details) can be wrong for a later step: if a tool exists for that fact,
  still call it. Skip a step only when a main field of an earlier result answers it exactly.
- Do not repeat a detail that has its own field (a sport, a league, a year, a place) inside a name or query field.
- In the first call for a step, fill every field whose value the question gives (a name, a team, a round
  such as "first-round pick" = round 1, a year, a role, a nationality, a contribution or title). If a tool
  has both a free-text query field and a structured field for the same detail, fill the structured field too.
- Options that change a computation (case_sensitive, ignore_spaces, ordered, ...) are set only when the
  question states them. Letters are counted case-insensitively unless the question says otherwise.
- Text and number steps on server tools are computed locally for free when their arguments are plain.
"""

PEOPLE_V2 = """- If a result lists several people, pick only the one the result shows matches the question: the role it
  names (daughter, son, mother, husband, ...) and the gender it implies. If the result does not show this,
  narrow the search (for example a gender or relationship parameter the tool offers) instead of guessing.
"""
PEOPLE_V5 = """- If a result gives exactly one person for the relationship you asked (for example one sibling when the
  question says brother), use that person. Do not try to confirm gender or role from a name.
- Only if a result lists several people, pick the one the result shows matches the question (the role it
  names, the gender it states). If it does not show this, narrow the search with a parameter the tool offers.
- In lookups, write names without titles (Sir, Dr, ...) unless the question uses the title, and leave
  include_titles-style options off.
"""
ANSWER_NOW = """- As soon as the last step of the chain is done, answer. Do not spend server calls to double-check
  facts you already have.
"""

SWITCH_V2 = "If another tool can do the same step, switch to it after at most 2 such results from the current tool."
SWITCH_V4 = ("After the FIRST such result, switch to another tool that can do the same step (keep the same person "
             "and relationship). Change this tool's arguments only when no other tool fits.")

NOT_FOUND = re.compile(
    r"not found|no data|no matching|no \w+ found|no relationship|no information|not available|not in database|"
    r"unavailable|\bunknown\b|\berror\b|tool call failed|invalid|no records?\b|no (\w+ ){1,3}found|"
    r"\"results\": \[\]|^\s*(\[\]|\{\})\s*$", re.IGNORECASE)
NON_LOOKUP = re.compile(r"palindrome|syllab|vowel|consonant|sort|longest|repeated|letter|char_|character_|_char$|length|count|"
                        r"digit|prime|sum|differ|arith|year_calc|previous_year|next_year|reverse|concat|binary|ascii")


LOOKUP_SUFFIX = re.compile(r"_(search|lookup|query|retriever|identifier|info)$")


def _is_lookup(name):
    """A fact lookup tool (not a text/number tool). A name ending like a search tool wins over the
    text-tool words, so film_character_search is a lookup."""
    if router.has_rule(name):
        return False
    return bool(LOOKUP_SUFFIX.search(name)) or not NON_LOOKUP.search(name)


def _switch_note(tool_name, all_names):
    others = [n for n in all_names if n != tool_name and _is_lookup(n)]
    if not others:
        return ""
    return (f"\n[NOTE: no result. In tests, after a 'not found' another lookup tool found the fact most of the "
            f"time; retrying the same tool rarely worked. Other lookup tool(s) here: {', '.join(others)}. "
            f"Try one of them for the same step before changing this tool's arguments.]")


QUERY_KEYS = ("query", "search_query", "keywords", "keyword")


def _query_note(args):
    """After a failed free-text search: in our logs a query equal to the key term alone (and the same term in the
    structured field) worked 3/3 times; queries with extra words worked 4/46."""
    q = next((args[k] for k in QUERY_KEYS if isinstance(args.get(k), str)), None)
    if q is None or len(q.split()) <= 1:
        return ""
    return ("\n[NOTE: free-text search failed. Next, send as the query only the key term itself, exactly as the "
            "question writes it, with no other words, and put the same term in the "
            "matching structured field if the tool has one.]")


LETTER_TOOL = re.compile(r"letter|character|char_|_char|ascii|binary|substring")
NAME_PART_Q = re.compile(r"\b(first|last|given|family) name\b|\bsurname\b", re.IGNORECASE)


def _name_part_note(tool_name, args, question):
    """A letter tool used on a full name when the question asks about a name part (task 052: the first letter of
    "Arman Voss" was given for the first letter of the LAST name). In all logs: 5 such calls, 3 in failed tasks."""
    if not LETTER_TOOL.search(tool_name) or "count" in tool_name or not NAME_PART_Q.search(question):
        return ""
    vals = [v for v in args.values() if isinstance(v, str)] + \
           [i for v in args.values() if isinstance(v, list) for i in v if isinstance(i, str)]
    if not any(len(v.split()) > 1 and all(w[:1].isupper() for w in v.split()) for v in vals):
        return ""
    return ("\n[NOTE: this input has several words. If the question asks about the first name or the last name, "
            "extract that name part first and use the letter step on it.]")


def _next_hop_note(tool_name, all_names):
    others = [n for n in all_names if n != tool_name and _is_lookup(n)]
    if not others:
        return ""
    return (f"\n[NOTE: found. If the next step needs another lookup, start it with {' or '.join(others)}: in tests "
            f"the next fact came from the other lookup tool 94% of the time and from {tool_name} 21%.]")


TITLE = re.compile(r"^(Sir|Lady|Lord|Dame|Dr\.?|Mr\.?|Mrs\.?|Ms\.?)\s+(?=[A-Z])")
GENERIC_ARTICLE = re.compile(r"^(the|a|an)\s+(?=[a-z])")  # "the zoo" (lowercase = not a title of a work)


def _clean_value(v, question):
    if isinstance(v, list):
        return [_clean_value(x, question) for x in v]
    if not isinstance(v, str):
        return v
    m = TITLE.match(v)
    if m and not re.search(r"\b" + re.escape(m.group(1).rstrip(".")) + r"\b", question):
        v = v[m.end():]
    return GENERIC_ARTICLE.sub("", v)


def clean_lookup_args(args, question):
    """Lookup arguments without titles the question does not use and without a leading lowercase article.
    In our logs every lookup with "Sir <name>" (11) and with "the zoo" (22) failed; without them they worked."""
    return {k: _clean_value(v, question) for k, v in args.items()}


OPTION_KEY = re.compile(r"format|detail|source|max|confidence|fuzzy|variation|variant|include|language|threshold|"
                        r"verbose|limit|radius|precision|exact|strict|case|sort|depth|filter|context|mode|output|"
                        r"reliab|sensitiv", re.IGNORECASE)


def _lookup_key(name, args):
    """Same tool + same content arguments (options like output format or data source left out)."""
    return name, json.dumps({k: v for k, v in sorted(args.items()) if not OPTION_KEY.search(k)},
                            sort_keys=True, ensure_ascii=False).lower()


LOCAL_TEXT = """
LOCAL TOOLS (names start with local_)
- They run here and do NOT use the server tool budget. Use them for text and number steps on values you
  already have: picking first/last letters, lengths, counting characters, unique letters, two-letter
  combinations, reversing, joining, character codes, digit sums, arithmetic, prime factors, weekdays,
  and splitting a plain two-word name into first and last name.
- Facts (people, works, places, dates, numbers about them) come only from the server tools.
- Pass every option the question states, for example ignoring spaces or case sensitivity.
- If no local tool does exactly the step (for example syllables, vowels, consonants, palindromes, sorting
  letters, repeated letters, names with more than two words), use the server tool for it.
- Several local calls on values you already have may be sent in one turn.
"""

SEARCH_TEXT = """
FREE-TEXT SEARCH (tools with a query or keyword field)
- Start with a short query: the entity's name plus one keyword from the question,
  for example "<name> founded" or "<name> born".
- If that finds nothing, try 1-2 other short forms (another keyword, a synonym, or the name alone).
- Never write a long sentence as a query.
"""

FINAL_CHECK_TEXT = (
    "Before this answer is final, check it against the conversation:\n"
    "1. Every name, title, date and number in your chain comes from a tool result above, not from an assumption.\n"
    "2. Every person or item you picked is the one the question asks for (role, gender, side of the family).\n"
    "3. The last text or number step was done on the exact value the question names (first name, last name, "
    "full name, the right year) and with the options the question states (spaces, case, order). Look at "
    "the tool results themselves: if one looks wrong (for example a name part that does not match the full "
    "name, a space the question says to ignore), redo that step"
    + (" with a local tool" if CONFIG.get("local_tools") else "") + ".\n"
    "4. The format is exactly what the question asks for.\n"
    "If something is wrong, fix it now with tool calls. Then reply with only the final answer value "
    "(the same value if it was already right)."
)

GROUND_TEXT = (
    "Your answer \"{answer}\" does not appear in any tool result above. Every value must come from a tool. "
    "If you derived it yourself (a letter, a count, a sum, a joined or reversed string), compute it with a tool "
    "now: local tools and text/number tools are free. If a fact is missing, look it up while server calls are "
    "left. Then reply with only the final answer value."
)
ANNOTATION = re.compile(r"^\[(tool calls used|local tool|computed locally|NOTE)[^\n]*$", re.MULTILINE)


def _clean_answer(text):
    return text.strip().strip("\"'` ").rstrip(".").strip().lower()


def grounded(answer, messages):
    """True if the answer appears (case-insensitive, as a whole token) in a tool result of this task."""
    a = _clean_answer(answer)
    if not a:
        return False
    pattern = re.compile(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])")
    for m in messages:
        if getattr(m, "type", None) == "tool":
            text = ANNOTATION.sub("", str(m.content)).lower()
            if pattern.search(text):
                return True
    return False


# Final texts that are error messages, not answers (checked case-insensitively).
ERROR_ANSWER = re.compile(
    r"not found|no data|not available|unknown|unable|cannot|could not|couldn't|no information|"
    r"no matching|no specific|no relationship|no record|\berror\b|\bn/a\b|insufficient",
    re.IGNORECASE,
)
RETRY_TEXT = (
    "Your reply looks like an error message, not an answer to the question. "
    "If tool calls are left, you may keep searching with a different approach (another tool, other parameters). "
    "Otherwise give the best answer you can derive from the facts in the tool results above. "
    "In the end reply with only the answer value."
)


def _skipped_note(shared):
    """Tell the model which tool calls of its last turn were NOT run (then forget them)."""
    skipped, shared["skipped"] = shared["skipped"], []
    if not skipped:
        return ""
    listed = "; ".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})" for c in skipped)
    return (f"\n[NOTE: you sent {len(skipped) + 1} tool calls in one turn. Only this first call was run. "
            f"NOT run, no results exist for: {listed}. Call them one at a time if you still need them.]")


def _wrap_tools(tools, budget, shared):
    """Same server tools, but every result also shows the budget used/left and skipped calls.
    v4: plain text/number calls are computed locally (router); "not found" gets a note naming other tools."""
    used = shared.setdefault("used", {"n": 0})
    names = [t.name for t in tools]
    found = shared.setdefault("found", {})  # lookup key -> (server call number, result text, repeats served)

    def wrap(tool):
        def call(**kwargs):
            lookup = _is_lookup(tool.name)
            if lookup and CONFIG.get("clean_names"):
                kwargs = clean_lookup_args(kwargs, shared.get("question", ""))
            key = _lookup_key(tool.name, kwargs) if lookup else None
            if any(experience.PLACEHOLDER_RE.search(str(v)) for v in kwargs.values()):
                left = max(budget - used["n"], 0)
                return ("Not sent: an argument still contains a memory placeholder like <the value found in step N>. "
                        "Put the real value from that step's tool result in this run there. | server tool calls "
                        f"used: {used['n']}/{budget}, left: {left}")
            if key in found and CONFIG.get("repeat_guard") and found[key][2] == 0:
                n, text, _ = found[key]
                found[key] = (n, text, 1)
                left = max(budget - used["n"], 0)
                return (f"{text}\n[same question as server call #{n} of this task (only output options differ): its "
                        f"result is shown again, no server call made | server tool calls used: {used['n']}/{budget}, "
                        f"left: {left}]{_skipped_note(shared)}")
            if CONFIG.get("router"):
                local = router.route(tool.name, kwargs)
                if local is not None:
                    text = local if isinstance(local, str) else json.dumps(local, ensure_ascii=False)
                    left = max(budget - used["n"], 0)
                    return (f"{text}\n[computed locally, no server call | server tool calls used: "
                            f"{used['n']}/{budget}, left: {left}]"
                            f"{_name_part_note(tool.name, kwargs, shared.get('question', ''))}{_skipped_note(shared)}")
            used["n"] += 1
            result = tool.func(**kwargs)
            note = _skipped_note(shared)
            if result == BUDGET_TEXT_RU:
                return "Tool budget exhausted: no tool calls left. Give your final answer now." + note
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            miss = NOT_FOUND.search(text[:300])
            if CONFIG.get("switch_hint") and lookup and miss:
                note = _switch_note(tool.name, names) + (_query_note(kwargs) if CONFIG.get("query_hint") else "") + note
            if not lookup:
                note = _name_part_note(tool.name, kwargs, shared.get("question", "")) + note
            if lookup and not miss:
                found.setdefault(key, (used["n"], text, 0))
                if CONFIG.get("next_hop_hint") and not shared.get("memory_hint"):
                    note = _next_hop_note(tool.name, names) + note
            left = max(budget - used["n"], 0)
            return f"{text}\n[tool calls used: {used['n']}/{budget}, left: {left}]{note}"

        return StructuredTool.from_function(
            func=call, name=tool.name, description=tool.description, args_schema=tool.args_schema
        )

    return [wrap(t) for t in tools]


def _wrap_local_tools(shared, budget):
    """Local tools: their results show that they were free and how many server calls are left."""
    used = shared.setdefault("used", {"n": 0})

    def wrap(tool):
        def call(**kwargs):
            try:
                result = tool.func(**kwargs)
            except Exception as error:  # noqa: BLE001 - never crash the agent
                result = f"error: {type(error).__name__}: {error}"
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            left = max(budget - used["n"], 0)
            return f"{text}\n[local tool, free | server tool calls used: {used['n']}/{budget}, left: {left}]" \
                + _skipped_note(shared)

        return StructuredTool.from_function(
            func=call, name=tool.name, description=tool.description, args_schema=tool.args_schema
        )

    return [wrap(t) for t in make_local_tools()]


def _is_local(call):
    return call["name"].startswith("local_")


class OneToolCallAtATime(AgentMiddleware):
    """Turn off parallel tool calls, and keep only the first tool call if the model sends several."""

    def __init__(self, cut: bool, ask_api: bool, shared: dict, reasoning_effort=None):
        super().__init__()
        self.cut, self.ask_api, self.shared = cut, ask_api, shared
        self.reasoning_effort = reasoning_effort

    def wrap_model_call(self, request, handler):
        if "question" not in self.shared:  # the task's question, for clean_lookup_args
            first = next((m for m in request.messages if isinstance(m, HumanMessage)), None)
            self.shared["question"] = str(first.content) if first is not None else ""
            self.shared["memory_hint"] = (experience.hint(self.shared["question"])
                                          if CONFIG.get("experience_memory") else "")
        if self.shared.get("memory_hint"):
            # v6: the experience memory is shown under the question on every model turn (only in the
            # request; the agent state keeps the plain question)
            msgs, done = [], False
            for m in request.messages:
                if not done and isinstance(m, HumanMessage):
                    m, done = HumanMessage(content=f"{m.content}\n\n{self.shared['memory_hint']}"), True
                msgs.append(m)
            request = request.override(messages=msgs)
        settings = dict(request.model_settings)
        if self.ask_api:
            settings["parallel_tool_calls"] = False
        if self.reasoning_effort:
            settings["reasoning_effort"] = self.reasoning_effort
        if settings != request.model_settings:
            request = request.override(model_settings=settings)
        response = handler(request)
        messages = getattr(response, "result", None)
        for m in messages or []:
            # Several calls that are ALL local work on values the model already has, so they may run together.
            if (self.cut and isinstance(m, AIMessage) and len(m.tool_calls) > 1
                    and not all(_is_local(c) for c in m.tool_calls)):
                # Only the cut list is sent back to the API (langchain-openai uses message.tool_calls),
                # so the history stays consistent: one call, one result. The tool wrapper tells the
                # model which calls were skipped, so it does not think they ran.
                self.shared["skipped"] = m.tool_calls[1:]
                m.tool_calls = m.tool_calls[:1]
                m.additional_kwargs.pop("tool_calls", None)
        return response


def _system_prompt(budget):
    if CONFIG.get("prompt_version", 1) == 1:
        return SYSTEM_PROMPT_V1.replace("{budget}", str(budget))
    plan = PLAN_TEXT if CONFIG.get("plan_first") else ""
    local = LOCAL_TEXT if CONFIG.get("local_tools") else ""
    search = SEARCH_TEXT if CONFIG.get("search_rule") else ""
    v4 = CONFIG.get("prompt_version", 1) >= 4
    v5 = CONFIG.get("prompt_version", 1) >= 5
    return SYSTEM_PROMPT_V2.format(budget=budget, plan=plan, local=local, search=search,
                                   v4=V4_TEXT if v4 else "", switch_rule=SWITCH_V4 if v4 else SWITCH_V2,
                                   people_rule=PEOPLE_V5 if v5 else PEOPLE_V2, answer_now=ANSWER_NOW if v5 else "")


class AnswerCheck(AgentMiddleware):
    """Checks on the final reply (each at most once per task):
    - empty or error text -> RETRY_TEXT (answer_check)
    - an answer that appears in no tool result -> GROUND_TEXT (grounding_check, v4)
    - otherwise, the first real answer -> FINAL_CHECK_TEXT (final_check)"""

    def __init__(self, error_check: bool, final_check: bool, grounding_check: bool = False):
        super().__init__()
        self.retries_left = 1 if error_check else 0
        self.final_check_left = 1 if final_check else 0
        self.grounding_left = 1 if grounding_check else 0

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        text = last.text.strip()
        if text.startswith(LIMIT_PREFIX):
            return None
        if not text or ERROR_ANSWER.search(text):
            if self.retries_left <= 0:
                return None
            self.retries_left -= 1
            return {"messages": [HumanMessage(content=RETRY_TEXT)], "jump_to": "model"}
        if self.grounding_left > 0 and not grounded(text, state["messages"]):
            self.grounding_left -= 1
            return {"messages": [HumanMessage(content=GROUND_TEXT.format(answer=text[:80]))], "jump_to": "model"}
        if self.final_check_left <= 0:
            return None
        self.final_check_left -= 1
        return {"messages": [HumanMessage(content=FINAL_CHECK_TEXT)], "jump_to": "model"}


def build_agent(model, tools):
    budget = CONFIG["tool_budget"]
    shared = {"skipped": []}  # one per task: calls cut by the middleware, reported by the tool wrapper
    all_tools = _wrap_tools(tools, budget, shared)
    if CONFIG.get("local_tools"):
        all_tools += _wrap_local_tools(shared, budget)
    checks = CONFIG.get("answer_check") or CONFIG.get("final_check") or CONFIG.get("grounding_check")
    return create_agent(
        model=model,
        tools=all_tools,
        system_prompt=_system_prompt(budget),
        middleware=[
            OneToolCallAtATime(
                cut=not CONFIG["parallel_tool_calls"],
                ask_api=not CONFIG["parallel_tool_calls"] and CONFIG.get("send_parallel_flag", False),
                shared=shared,
                reasoning_effort=CONFIG.get("reasoning_effort"),
            ),
            *([AnswerCheck(bool(CONFIG.get("answer_check")), bool(CONFIG.get("final_check")),
                           bool(CONFIG.get("grounding_check")))]
              if checks else []),
            ModelCallLimitMiddleware(run_limit=CONFIG["max_model_calls"], exit_behavior="end"),
        ],
    )


def extract_answer(question, messages):
    """Final answer from the message list, or None. Never returns the limit-exceeded text."""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls:
            text = m.text.strip()
            if text and not text.startswith(LIMIT_PREFIX):
                return text, "final_ai_message"
            if text.startswith(LIMIT_PREFIX):
                return None, "model_call_limit_reached"
    return None, "no_final_message"
