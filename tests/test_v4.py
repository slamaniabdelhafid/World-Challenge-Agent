"""Offline test of agent_c v4: router, not-found note, grounding check. Scripted model, fake server tools."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/


from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

import agent_c


class Scripted(BaseChatModel):
    script: list

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


server_calls = []


def make(name, props, answer):
    schema = {"type": "object", "properties": {p: {"type": "string"} for p in props}, "required": props[:1]}

    def f(**kw):
        server_calls.append((name, kw))
        return answer(kw) if callable(answer) else answer
    return StructuredTool.from_function(func=f, name=name, description="d", args_schema=schema)


tools = [
    make("family_relationship_finder", ["individual_name", "relationship_type"],
         lambda kw: "Anne March" if kw["individual_name"] == "Eva Merrin" else "Error: No matching relationship found."),
    make("enhanced_family_relationship_finder", ["person_name", "relationship_type"], "Iris Bell"),
    make("extract_first_name", ["full_name"], {"first_name": "Iris bell"}),   # the buggy server tool
]


def tc(name, args, i):
    return {"name": name, "args": args, "id": f"c{i}", "type": "tool_call"}


def run(script):
    server_calls.clear()
    out = agent_c.build_agent(Scripted(script=script), tools).invoke(
        {"messages": [{"role": "user", "content": "Q?"}]}, config={"recursion_limit": agent_c.RECURSION_LIMIT})
    return out["messages"]


msgs = run([
    AIMessage(content="Plan", tool_calls=[tc("family_relationship_finder", {"individual_name": "Eva Merrin", "relationship_type": "mother"}, 1)]),
    AIMessage(content="", tool_calls=[tc("family_relationship_finder", {"individual_name": "Anne March", "relationship_type": "mother"}, 2)]),
    AIMessage(content="", tool_calls=[tc("enhanced_family_relationship_finder", {"person_name": "Anne March", "relationship_type": "mother"}, 3)]),
    AIMessage(content="", tool_calls=[tc("extract_first_name", {"full_name": "Iris Bell", "handle_hyphenated": True}, 4)]),
    AIMessage(content="sb"),                       # derived in the head -> grounding check fires
    AIMessage(content="", tool_calls=[tc("local_join", {"parts": ["s", "b"], "case": "lower"}, 5)]),
    AIMessage(content="sb"),                       # now grounded -> accepted
])
print("server calls:", [n for n, _ in server_calls], "(expect 3: extract_first_name must be routed)")
for m in msgs:
    if isinstance(m, ToolMessage):
        print(f"  {m.name}: {m.content[:230]!r}")
print("human messages:", [m.content[:50] for m in msgs if isinstance(m, HumanMessage)][1:])
print("answer:", agent_c.extract_answer("Q?", msgs))

msgs = run([AIMessage(content="2002"), AIMessage(content="2002")])
print("\nmade-up answer: retries =", [m.content[:45] for m in msgs if isinstance(m, HumanMessage)][1:],
      "| final:", agent_c.extract_answer("Q?", msgs), "(sent back once, then accepted: no endless loop)")
p = agent_c._system_prompt(10)
print("prompt: v4 rules", "Read the WHOLE result" in p, "| switch v4", "After the FIRST such result" in p,
      "| 'fictional'", "fictional" in p.lower(), "| leftover braces", "{" in p.replace("{}", ""))
