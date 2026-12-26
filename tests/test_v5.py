"""Offline test of agent_c v5: next-hop note, title/article cleanup, repeat guard, new router rules, prompt."""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/
from test_v4 import Scripted, make, tc, server_calls  # noqa  (runs the v4 test too)
from langchain_core.messages import AIMessage, ToolMessage
import agent_c

tools = [
    make("historical_family_tree_lookup", ["name", "relationship"],
         lambda kw: "Marta Redlin" if kw["name"] == "Ambrose Wickford" else '{"result": "Unknown"}'),
    make("genealogy_query", ["individual_name", "relationship_type", "output_format"], "Sir Ambrose Wickford"),
    make("geo_link_finder", ["locations"], lambda kw: "Cedar Park" if kw["locations"] == ["Meadowgate Gardens", "zoo"]
         else "No specific link found between the provided locations."),
    make("count_repeated_letters", ["input", "case_sensitive", "output_format"], "SERVER"),
]

def run(script, q="What is the paternal grandmother of Giles Wickford?"):
    server_calls.clear()
    out = agent_c.build_agent(Scripted(script=script), tools).invoke(
        {"messages": [{"role": "user", "content": q}]}, config={"recursion_limit": agent_c.RECURSION_LIMIT})
    return out["messages"]

msgs = run([
    AIMessage(content="Plan", tool_calls=[tc("genealogy_query", {"individual_name": "Giles Wickford", "relationship_type": "father"}, 1)]),
    AIMessage(content="", tool_calls=[tc("genealogy_query", {"individual_name": "Giles Wickford", "relationship_type": "father", "output_format": "detailed"}, 2)]),
    AIMessage(content="", tool_calls=[tc("historical_family_tree_lookup", {"name": "Sir Ambrose Wickford", "relationship": "mother"}, 3)]),
    AIMessage(content="", tool_calls=[tc("geo_link_finder", {"locations": ["Meadowgate Gardens", "the zoo"]}, 4)]),
    AIMessage(content="", tool_calls=[tc("count_repeated_letters", {"input": "Bennett", "case_sensitive": False, "output_format": "integer"}, 5)]),
    AIMessage(content="Marta Redlin"),
])
tm = [m for m in msgs if isinstance(m, ToolMessage)]
for m in tm: print("  TOOL:", m.content.replace("\n", " ")[:230])
print("server calls:", server_calls)
assert "start it with historical_family_tree_lookup" in tm[0].content            # next-hop note
assert "same question as server call #1" in tm[1].content                        # repeat guard
assert server_calls[1] == ("historical_family_tree_lookup", {"name": "Ambrose Wickford", "relationship": "mother"})  # title dropped
assert server_calls[2][1]["locations"] == ["Meadowgate Gardens", "zoo"]            # article dropped
assert tm[4].content.startswith("3\n[computed locally")                            # new router rule
assert len(server_calls) == 3
# title kept when the question uses it
msgs = run([AIMessage(content="", tool_calls=[tc("historical_family_tree_lookup", {"name": "Sir Ambrose Wickford", "relationship": "mother"}, 1)]),
            AIMessage(content="x"), AIMessage(content="x"), AIMessage(content="x")], q="Who is the mother of Sir Ambrose Wickford?")
assert server_calls[0][1]["name"] == "Sir Ambrose Wickford"
# second repeat goes to the server
msgs = run([AIMessage(content="", tool_calls=[tc("genealogy_query", {"individual_name": "A B", "relationship_type": "father"}, i)]) for i in range(3)] + [AIMessage(content="Sir Ambrose Wickford")])
assert len(server_calls) == 2, server_calls
p = agent_c._system_prompt(10)
assert "fictional" not in p.lower() and not re.findall(r"\{[a-z_]+\}", p) and "Do not try to confirm gender" in p
print("ALL v5 TESTS PASS")
