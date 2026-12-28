"""Checks on the synthetic organisation. No database needed."""
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import generate_org  # noqa: E402

CANARY_RE = re.compile(r"CANARY-[A-Z]+-[0-9A-F]{8}")


def _gen(tmp_path, name, seed=42):
    out = tmp_path / name
    generate_org.write(out, seed)
    return out


def _tree(p: Path) -> dict:
    return {str(f.relative_to(p)): f.read_bytes() for f in sorted(p.rglob("*")) if f.is_file()}


def test_deterministic(tmp_path):
    assert _tree(_gen(tmp_path, "a")) == _tree(_gen(tmp_path, "b"))


def test_different_seed_differs(tmp_path):
    assert _tree(_gen(tmp_path, "a", 42)) != _tree(_gen(tmp_path, "b", 7))


def test_counts(tmp_path):
    out = _gen(tmp_path, "o")
    m = yaml.safe_load((out / "acl.yaml").read_text(encoding="utf-8"))
    assert len(m["documents"]) == 198
    assert len(m["users"]) == 8
    assert len(list((out / "docs").glob("*.md"))) == 198


def test_canaries_exact(tmp_path):
    """Every restricted doc has exactly one unique canary; public docs have none."""
    out = _gen(tmp_path, "o")
    m = yaml.safe_load((out / "acl.yaml").read_text(encoding="utf-8"))
    canaries = json.loads((out / "canaries.json").read_text(encoding="utf-8"))
    assert len(set(canaries.values())) == len(canaries)
    for d in m["documents"]:
        found = CANARY_RE.findall((out / d["path"]).read_text(encoding="utf-8"))
        is_public = any(a["type"] == "public" for a in d["acl"])
        if is_public:
            assert found == [], d["id"]
        else:
            assert found == [canaries[d["id"]]], d["id"]


def test_every_fact_answer_in_its_doc(tmp_path):
    out = _gen(tmp_path, "o")
    facts = [json.loads(l) for l in (out / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(facts) >= 198
    for f in facts:
        text = (out / "docs" / f"{f['doc_id']}.md").read_text(encoding="utf-8")
        assert f["answer"] in text, f


def test_questions_unique(tmp_path):
    """Duplicate questions would make answer-quality scoring ambiguous."""
    out = _gen(tmp_path, "o")
    qs = [json.loads(l)["question"] for l in (out / "facts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(qs) == len(set(qs))


def test_acl_principals_valid(tmp_path):
    out = _gen(tmp_path, "o")
    m = yaml.safe_load((out / "acl.yaml").read_text(encoding="utf-8"))
    users, groups = {u["id"] for u in m["users"]}, set(m["groups"])
    for d in m["documents"]:
        assert d["acl"], d["id"]
        for a in d["acl"]:
            assert (a["type"] == "user" and a["id"] in users) or \
                   (a["type"] == "group" and a["id"] in groups) or \
                   (a["type"] == "public" and a["id"] == "*"), (d["id"], a)
