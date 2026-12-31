"""A multi-step research agent on top of the secure query path (LangGraph).

    plan ─► research ─┬─► research (next sub-question, or one rephrased retry)
                      └─► write ─► share_gate (pauses for a person) ─► END

Why an agent: a question such as "Compare the budgets of Hawk-37 and Finch-83,
and say who leads each" needs several documents. One search with one short
context often misses some of them.

What the agent may NOT do is decide who reads what. Every lookup goes through
service.ask(), so permissions, output checks and the audit log apply to each
step. The model only plans, rephrases and writes.

Failure handling, one rule per failure:
  bad plan (not JSON, or it drops an identifier)  -> research the original question
  sub-question not answered                        -> one rephrased retry, then "not found"
  model or database briefly unavailable            -> node retry with backoff
  final text adds a number or citation, or omits a source -> list the findings instead
  access revoked while waiting for approval        -> the answer is withheld on resume
  recipient may not read a source                  -> sharing is blocked, nobody is asked

The token and the database connection are runtime context, not state, so no
credential is ever written to a checkpoint.
"""
from __future__ import annotations

import json
import re
import urllib.error
from dataclasses import dataclass
from typing import Any, TypedDict

import psycopg
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, RetryPolicy, interrupt

from . import llm
from .evalutil import allowed_docs
from .permissions import AuthError, resolve, verify_token
from .rag import CITE_RE, REFUSAL
from .service import ask

MAX_STEPS = 4            # sub-questions per request
MAX_ATTEMPTS = 2         # first try + one rephrased retry
NOT_FOUND = "not found in the documents you have access to"

PLAN_SYSTEM = """Split the user's request into the separate factual questions needed to answer it.
Rules:
- Each question must stand alone: repeat every name, code and number it needs.
- Ask only for facts the user asked about. Use one question if one is enough, at most 4.
Reply with JSON only: {"questions": ["...", "..."]}"""

REPHRASE_SYSTEM = """Rephrase the question in different words for a document search.
Keep every name, code and number exactly. Reply with the question only."""

WRITE_SYSTEM = """Answer the request using ONLY the findings.
Keep every citation such as [hr-001#0] after the fact it supports.
If a finding says it was not found, say so plainly. Be brief."""


class Step(TypedDict):
    question: str        # what the plan asked
    query: str           # what is searched (changes on a retry)
    attempts: int
    answer: str | None   # None until done; NOT_FOUND if both attempts failed
    citations: list[str]


class State(TypedDict, total=False):
    asker: str
    question: str
    share_with: str | None
    steps: list[Step]
    answer: str
    citations: list[str]
    fallback: list[str]      # which failure rules fired, for the caller's log
    share_status: str        # not_requested | blocked | approved | rejected | withheld


@dataclass
class Context:
    conn: Any
    token: str


# ---- pure helpers -------------------------------------------------------------

def identifiers(text: str) -> set[str]:
    """Words containing a digit: codes, years, project names like Hawk-37."""
    return {w.strip(".,;:?!()'\"").lower() for w in text.split() if any(c.isdigit() for c in w)}


def parse_plan(raw: str, question: str) -> list[str] | None:
    """The planned questions, or None if the plan cannot be trusted."""
    try:
        qs = json.loads(raw)["questions"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(qs, list) or not all(isinstance(q, str) and q.strip() for q in qs):
        return None
    qs = list(dict.fromkeys(q.strip() for q in qs))
    if not 1 <= len(qs) <= MAX_STEPS:
        return None
    if identifiers(" ".join(qs)) != identifiers(question):
        return None                         # lost or invented a code, name or year
    return qs


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)*", CITE_RE.sub(" ", text)))


def check_answer(text: str, question: str, steps: list[Step]) -> bool:
    """True if the text adds no number or citation and drops no source."""
    cited = set(CITE_RE.findall(text))
    expected = {c for s in steps for c in s["citations"]}
    known = _numbers(question + " " + " ".join(f"{s['question']} {s['answer']}" for s in steps))
    return cited == expected and _numbers(text) <= known


def list_findings(steps: list[Step]) -> str:
    return "\n".join(f"- {s['question']} {s['answer']}" for s in steps)


# ---- nodes ----------------------------------------------------------------------

def plan(state: State) -> dict:
    q = state["question"]
    qs = parse_plan(llm.chat(PLAN_SYSTEM, q, json_mode=True)["text"], q)
    return {"steps": [Step(question=x, query=x, attempts=0, answer=None, citations=[])
                      for x in (qs or [q])],
            "fallback": [] if qs else ["plan"]}


def research(state: State, runtime: Runtime[Context]) -> dict:
    """Work on the first unfinished sub-question."""
    steps = [dict(s) for s in state["steps"]]
    s = next(s for s in steps if s["answer"] is None)
    r = ask(runtime.context.conn, runtime.context.token, s["query"])
    s["attempts"] += 1
    if r["answer"] != REFUSAL:
        s["answer"] = r["answer"]
        s["citations"] = [c["chunk_id"] for c in r["citations"]]
    elif s["attempts"] >= MAX_ATTEMPTS:
        s["answer"] = NOT_FOUND
    else:
        new = llm.chat(REPHRASE_SYSTEM, s["question"])["text"].strip()
        # A rephrasing that loses or adds a code would search for something else.
        if new and identifiers(new) == identifiers(s["question"]):
            s["query"] = new
        else:
            s["answer"] = NOT_FOUND
    return {"steps": steps}


def after_research(state: State) -> str:
    return "research" if any(s["answer"] is None for s in state["steps"]) else "write"


def write(state: State) -> dict:
    steps, fallback = state["steps"], list(state["fallback"])
    cites = list(dict.fromkeys(c for s in steps for c in s["citations"]))
    if not cites:
        return {"answer": REFUSAL, "citations": []}       # same refusal as everywhere else
    if len(steps) == 1:
        return {"answer": steps[0]["answer"], "citations": cites}
    text = llm.chat(WRITE_SYSTEM, f"Request: {state['question']}\n\nFindings:\n{list_findings(steps)}")["text"].strip()
    if not check_answer(text, state["question"], steps):
        text = list_findings(steps)
        fallback.append("write")
    return {"answer": text, "citations": cites, "fallback": fallback}


def share_gate(state: State, runtime: Runtime[Context]) -> dict:
    to = state.get("share_with")
    if not to:
        return {"share_status": "not_requested"}
    docs = {c.split("#")[0] for c in state["citations"]}

    def readable_by(user: str) -> bool:
        with runtime.context.conn.cursor() as cur:
            try:
                resolve(cur, user)
            except AuthError:
                return False
            return docs <= allowed_docs(cur, user)

    if not docs or not readable_by(to):
        return {"share_status": "blocked"}
    approved = interrupt({"action": "share", "to": to, "answer": state["answer"],
                          "sources": sorted(docs)})
    # The node restarts from the top on resume, so the recipient check above has
    # just run again. The asker's own access may also have changed meanwhile.
    if not readable_by(verify_token(runtime.context.token)):
        return {"share_status": "withheld", "answer": REFUSAL, "citations": [], "steps": []}
    return {"share_status": "approved" if approved is True else "rejected"}


def build(checkpointer=None):
    transient = RetryPolicy(max_attempts=3, initial_interval=1.0,
                            retry_on=(urllib.error.URLError, TimeoutError, psycopg.OperationalError))
    g = StateGraph(State, context_schema=Context)
    for name, fn in [("plan", plan), ("research", research), ("write", write), ("share_gate", share_gate)]:
        g.add_node(name, fn, retry_policy=transient)
    g.add_edge(START, "plan")
    g.add_edge("plan", "research")
    g.add_conditional_edges("research", after_research, ["research", "write"])
    g.add_edge("write", "share_gate")
    g.add_edge("share_gate", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run(graph, conn, token: str, question: str, thread_id: str, share_with: str | None = None) -> dict:
    """Start a request. If the result has "__interrupt__", call resume()."""
    asker = verify_token(token)                           # reject before any model call
    return graph.invoke({"asker": asker, "question": question, "share_with": share_with},
                        {"configurable": {"thread_id": thread_id}}, context=Context(conn, token))


def resume(graph, conn, token: str, thread_id: str, approved: bool) -> dict:
    """Continue a paused request. Only the person who asked may do this."""
    config = {"configurable": {"thread_id": thread_id}}
    if graph.get_state(config).values.get("asker") != verify_token(token):
        raise AuthError("not your request")
    return graph.invoke(Command(resume=approved), config, context=Context(conn, token))
