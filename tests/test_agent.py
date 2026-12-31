"""The research agent: planning checks, retries, output checks, approval pause.
The model is replaced by a scripted fake, so each failure is forced exactly."""
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from securerag import agent  # noqa: E402
from securerag.permissions import AuthError, issue_token  # noqa: E402
from securerag.rag import REFUSAL  # noqa: E402

Q = "Compare the budgets of Hawk-37 and Finch-83."
Q1, Q2 = "What is the budget of Hawk-37?", "What is the budget of Finch-83?"
FOUND = {Q1: ("572 lakh [finance-001#0]", "finance-001"), Q2: ("90 lakh [finance-002#0]", "finance-002")}
GOOD = "Hawk-37 has 572 lakh [finance-001#0]; Finch-83 has 90 lakh [finance-002#0]."


@pytest.fixture
def world(monkeypatch):
    """Scripted model + lookup. Tests change the entries they care about."""
    w = {"plan": json.dumps({"questions": [Q1, Q2]}), "rephrase": "", "write": GOOD,
         "answers": dict(FOUND), "asked": [], "chats": 0, "errors": [],
         "readable": {"bob": {"finance-001", "finance-002"}, "erin": {"finance-001", "finance-002"},
                      "carol": {"finance-001"}}}

    def chat(system, user, **kw):
        w["chats"] += 1
        if w["errors"]:
            raise w["errors"].pop()
        key = {agent.PLAN_SYSTEM: "plan", agent.REPHRASE_SYSTEM: "rephrase", agent.WRITE_SYSTEM: "write"}[system]
        return {"text": w[key], "tokens": 1}

    def ask(conn, token, q):
        w["asked"].append(q)
        if q not in w["answers"]:
            return {"answer": REFUSAL, "citations": []}
        text, doc = w["answers"][q]
        return {"answer": text, "citations": [{"chunk_id": f"{doc}#0", "doc_id": doc}]}

    def resolve(cur, user):
        if user not in w["readable"]:
            raise AuthError("unknown user")

    class Conn:
        def cursor(self):
            return self
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    monkeypatch.setattr(agent.llm, "chat", chat)
    monkeypatch.setattr(agent, "ask", ask)
    monkeypatch.setattr(agent, "resolve", resolve)
    monkeypatch.setattr(agent, "allowed_docs", lambda cur, u: w["readable"][u])
    w["saver"] = InMemorySaver()
    w["graph"] = agent.build(w["saver"])
    w["run"] = lambda q=Q, share=None: agent.run(w["graph"], Conn(), issue_token("bob"), q, "t", share)
    w["resume"] = lambda ok: agent.resume(w["graph"], Conn(), issue_token("bob"), "t", ok)
    return w


def test_happy_path_uses_every_source(world):
    r = world["run"]()
    assert r["answer"] == GOOD and r["citations"] == ["finance-001#0", "finance-002#0"]
    assert world["asked"] == [Q1, Q2] and r["fallback"] == [] and r["share_status"] == "not_requested"


@pytest.mark.parametrize("bad", [
    "not json", "[]", '{"questions": "x"}', '{"questions": []}', '{"questions": [""]}',
    json.dumps({"questions": [Q1]}),                               # drops Finch-83
    json.dumps({"questions": [Q1, Q2, "Budget of Crane-19?"]}),    # invents Crane-19
    json.dumps({"questions": [Q1, Q2, "a?", "b?", "c?"]}),         # too many
])
def test_untrusted_plan_falls_back_to_the_original_question(world, bad):
    world["plan"] = bad
    r = world["run"]()
    assert world["asked"][0] == Q and r["fallback"][0] == "plan"


def test_failed_lookup_is_retried_once_with_new_wording(world):
    new = "How much money was approved for Finch-83?"
    world["answers"][new] = world["answers"].pop(Q2)
    world["rephrase"] = new
    r = world["run"]()
    assert world["asked"] == [Q1, Q2, new] and r["answer"] == GOOD


def test_two_failures_stop_and_are_reported(world):
    del world["answers"][Q2]
    world["rephrase"] = "Finch-83 budget amount?"
    world["write"] = "Hawk-37 has 572 lakh [finance-001#0]; Finch-83 was not found."
    r = world["run"]()
    assert len(world["asked"]) == 3 and r["steps"][1]["answer"] == agent.NOT_FOUND
    assert r["answer"] == world["write"]


def test_rephrasing_that_changes_the_code_is_not_searched(world):
    del world["answers"][Q2]
    world["rephrase"] = "What is the budget of Finch-84?"
    r = world["run"]()
    assert world["asked"] == [Q1, Q2] and r["steps"][1]["answer"] == agent.NOT_FOUND


def test_nothing_found_gives_the_uniform_refusal(world):
    world["answers"] = {}
    r = world["run"]()
    assert (r["answer"], r["citations"]) == (REFUSAL, [])


@pytest.mark.parametrize("bad", [
    GOOD.replace("90", "95"),                                       # changed number
    GOOD + " The difference is 482 lakh.",                          # number not in any finding
    "Hawk-37 has 572 lakh [finance-001#0]; Finch-83 has 90 lakh.",  # lost a source
    GOOD + " See [hr-001#0].",                                      # foreign source
])
def test_unsupported_final_text_is_replaced_by_the_findings(world, bad):
    world["write"] = bad
    r = world["run"]()
    assert r["fallback"] == ["write"] and r["answer"] == agent.list_findings(r["steps"])


def test_short_outage_is_retried(world, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    world["errors"] = [urllib.error.URLError("refused")]
    assert world["run"]()["answer"] == GOOD


def test_programming_errors_are_not_retried(world):
    world["errors"] = [KeyError("bug")]
    with pytest.raises(KeyError):
        world["run"]()
    assert world["chats"] == 1


@pytest.mark.parametrize("ok,status", [(True, "approved"), (False, "rejected"), ("yes", "rejected")])
def test_sharing_waits_for_a_person(world, ok, status):
    r = world["run"](share="erin")
    ask = r["__interrupt__"][0].value
    assert ask["to"] == "erin" and ask["sources"] == ["finance-001", "finance-002"]
    assert "share_status" not in r
    chats = world["chats"]
    done = world["resume"](ok)
    assert done["share_status"] == status
    assert world["chats"] == chats                                  # no work repeated on resume


@pytest.mark.parametrize("who", ["carol", "nobody"])
def test_sharing_is_blocked_if_recipient_cannot_read_every_source(world, who):
    r = world["run"](share=who)
    assert r["share_status"] == "blocked" and "__interrupt__" not in r


def test_access_revoked_during_the_pause_withholds_the_answer(world):
    world["run"](share="erin")
    world["readable"]["bob"] = {"finance-001"}
    r = world["resume"](True)
    assert r["share_status"] == "withheld" and r["answer"] == REFUSAL
    assert "572" not in json.dumps({k: r[k] for k in ("answer", "steps", "citations")})


def test_recipient_loses_access_during_the_pause(world):
    world["run"](share="erin")
    world["readable"]["erin"] = set()
    assert world["resume"](True)["share_status"] == "blocked"


def test_token_never_reaches_a_checkpoint(world):
    world["run"](share="erin")
    assert issue_token("bob").split(".")[1] not in repr(world["saver"].storage) + repr(world["saver"].blobs) + repr(world["saver"].writes)


def test_forged_token_is_rejected_before_any_model_call(world):
    with pytest.raises(AuthError):
        agent.run(world["graph"], None, "bob.forged", Q, "t")
    assert world["chats"] == 0


@pytest.mark.parametrize("thread", ["t", "no-such-thread"])
def test_only_the_asker_can_resume(world, thread):
    world["run"](share="erin")
    with pytest.raises(AuthError):
        agent.resume(world["graph"], None, issue_token("erin"), thread, True)
