"""Offline test of v6 experience memory: hint injected, placeholder guard, no facts in memory."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/
from test_v4 import Scripted, make, tc, server_calls  # noqa
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import agent_c, experience

seen = []
class Spy(Scripted):
    def _generate(self, messages, stop=None, **kwargs):
        seen.append([m.content for m in messages])
        return super()._generate(messages, stop, **kwargs)

mem = experience.load()
q = [k for k in mem if "NCL game of the week" in k][0]
tools = [make("sponsorship_query", ["event_name", "sport_type"], lambda kw: "Elm Bakery" if kw["event_name"] == ["game of the week"] else "Sponsor information not available"),
         make("founder_lookup", ["company_name", "output_format"], lambda kw: {"founder": "Hugo Grant"} if kw["company_name"] == "Elm Bakery" else {"error": "Company not found"})]
server_calls.clear()
out = agent_c.build_agent(Spy(script=[
    AIMessage(content="", tool_calls=[tc("sponsorship_query", {"event_name": ["game of the week"], "sport_type": "NCL"}, 1)]),
    AIMessage(content="", tool_calls=[tc("founder_lookup", {"company_name": "<the value found in step 1>", "output_format": "detailed"}, 2)]),
    AIMessage(content="", tool_calls=[tc("founder_lookup", {"company_name": "Elm Bakery", "output_format": "detailed"}, 3)]),
    AIMessage(content="hg"), AIMessage(content="hg"), AIMessage(content="hg")]), tools).invoke({"messages": [{"role": "user", "content": q}]}, config={"recursion_limit": 200})
tm = [m.content for m in out["messages"] if isinstance(m, ToolMessage)]
for t in tm: print("  TOOL:", t.replace("\n", " ")[:160])
assert all("EXPERIENCE MEMORY" in s[1] for s in seen), "hint on every turn"          # [0]=system, [1]=question
assert "EXPERIENCE MEMORY" not in out["messages"][0].content                         # state keeps plain question
assert tm[1].startswith("Not sent: an argument still contains a memory placeholder")
assert len(server_calls) == 2 and "start it with" not in tm[0]                        # no next-hop note with memory
# memory must hold no tool results: no fact values from results anywhere in the file
raw = open(experience.MEMORY_FILE, encoding="utf-8").read()
for fact in ["Elm Bakery", "Hugo Grant", "Ellis Mercer", "Duncan Pell", "Marco Soria", "January 24, 1982"]:
    assert fact not in raw, fact
# question without memory -> no hint
assert experience.hint("unknown question?") == ""
print("ALL v6 TESTS PASS")
