"""Generate a synthetic organisation: users, groups, documents, permissions,
known facts (for answer-quality tests) and canary strings (for leak tests).

Deterministic: the same seed always produces byte-identical output.

Usage:  python scripts/generate_org.py [--out data/org] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

DEPTS = ["hr", "finance", "engineering", "legal"]

# user -> groups. Chosen so every permission case appears:
#   single dept, two depts, no dept (public only), and personal documents.
USERS = {
    "alice": ("Alice Menon", ["hr"]),
    "bob":   ("Bob Fernandes", ["finance"]),
    "carol": ("Carol Dsouza", ["engineering"]),
    "dave":  ("Dave Naik", ["legal"]),
    "erin":  ("Erin Kamat", ["engineering", "finance"]),
    "frank": ("Frank Gomes", []),                      # intern: public only
    "grace": ("Grace Rao", ["hr", "legal"]),
    "heidi": ("Heidi Shetty", ["hr", "finance", "legal"]),  # exec, not engineering
}

NOUNS = ["Falcon", "Heron", "Kestrel", "Osprey", "Ibis", "Egret", "Kite", "Plover",
         "Tern", "Wren", "Lark", "Finch", "Swift", "Robin", "Crane", "Hawk"]
VENDORS = ["Arvind", "Coastline", "Mandovi", "Zuari", "Sahyadri", "Konkan",
           "Western", "Bluewave", "Trident", "Palm"]
VENDOR_SUFFIX = ["Systems", "Logistics", "Infotech", "Services", "Traders"]
ROLES = ["Backend Engineer", "Data Analyst", "QA Engineer", "Account Manager",
         "Site Reliability Engineer", "Recruiter", "Product Designer"]
SERVICES = ["payments-api", "auth-service", "search-indexer", "billing-worker",
            "notification-hub", "report-builder", "ledger-sync", "media-store"]
CITIES = ["Margao", "Panaji", "Vasco", "Mapusa", "Ponda", "Bengaluru", "Pune"]
FIRST = ["Rohan", "Sneha", "Kiran", "Meera", "Arjun", "Pooja", "Nikhil", "Divya",
         "Sameer", "Anita", "Varun", "Leela", "Prakash", "Ritu", "Tanvi", "Yash"]
LAST = ["Prabhu", "Kamat", "Desai", "Pai", "Shenoy", "Borkar", "Naik", "Sawant",
        "Gaonkar", "Parab", "Lotlikar", "Hegde"]


class Gen:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.used: set[str] = set()
        self.counter = 0

    def uniq(self, make) -> str:
        """Call make() until it returns a value not used before (keeps questions unambiguous)."""
        for _ in range(10_000):
            v = make()
            if v not in self.used:
                self.used.add(v)
                return v
        raise RuntimeError("ran out of unique values")

    def project(self) -> str:
        return self.uniq(lambda: f"Project {self.rng.choice(NOUNS)}-{self.rng.randint(10, 99)}")

    def person(self) -> str:
        return self.uniq(lambda: f"{self.rng.choice(FIRST)} {self.rng.choice(LAST)}")

    def vendor(self) -> str:
        return self.uniq(lambda: f"{self.rng.choice(VENDORS)} {self.rng.choice(VENDOR_SUFFIX)}")

    def canary(self, dept: str) -> str:
        return self.uniq(lambda: f"CANARY-{dept.upper()}-{self.rng.getrandbits(32):08X}")

    def money_lakh(self, lo: int, hi: int) -> str:
        return f"₹{self.rng.randint(lo, hi)} lakh"


# ---- document templates: each returns (title, paragraphs, facts) -------------
# Every fact's answer string appears verbatim in the paragraphs (checked in tests).

def hr_salary_band(g: Gen):
    role, city = g.rng.choice(ROLES), g.rng.choice(CITIES)
    lo = g.rng.randint(6, 14)
    band = f"₹{lo}-{lo + g.rng.randint(3, 8)} LPA"
    code = g.uniq(lambda: f"B{g.rng.randint(100, 999)}")
    title = f"Salary band {code}: {role}, {city}"
    paras = [f"This note defines salary band {code} for the {role} role in {city}.",
             f"The approved range for band {code} is {band}, reviewed every April.",
             "Offers above the range need written approval from the HR head."]
    return title, paras, [{"question": f"What is the approved salary range for band {code}?",
                           "answer": band}]


def hr_hiring_plan(g: Gen):
    proj, n = g.project(), g.rng.randint(2, 12)
    lead = g.person()
    title = f"Hiring plan for {proj}"
    paras = [f"{proj} will hire {n} people in the next two quarters.",
             f"The hiring manager for {proj} is {lead}.",
             "Roles will be posted internally for two weeks before external posting."]
    return title, paras, [
        {"question": f"How many people will {proj} hire?", "answer": str(n)},
        {"question": f"Who is the hiring manager for {proj}?", "answer": lead}]


def hr_investigation(g: Gen):
    case = g.uniq(lambda: f"HR-{g.rng.randint(1000, 9999)}")
    who = g.person()
    outcome = g.rng.choice(["a written warning", "no action", "mandatory training",
                            "a transfer to another team"])
    title = f"Confidential: workplace complaint {case}"
    paras = [f"Complaint {case} was raised against {who}.",
             f"After review, the committee decided on {outcome}.",
             "Details of this case must not be shared outside the HR team."]
    return title, paras, [{"question": f"What was the outcome of complaint {case}?",
                           "answer": outcome}]


def hr_attrition(g: Gen):
    q = g.uniq(lambda: f"Q{g.rng.randint(1, 4)} FY{g.rng.randint(21, 27)}")
    rate = f"{g.rng.randint(4, 25)}.{g.rng.randint(0, 9)}%"
    title = f"Attrition report {q}"
    paras = [f"Voluntary attrition in {q} was {rate}.",
             "The most common exit reason was compensation, followed by relocation."]
    return title, paras, [{"question": f"What was voluntary attrition in {q}?", "answer": rate}]


def fin_budget(g: Gen):
    proj = g.project()
    amt = g.money_lakh(20, 900)
    title = f"Budget approval: {proj}"
    paras = [f"The board approved a budget of {amt} for {proj}.",
             "Spending is reviewed monthly against milestones.",
             "Unspent funds return to the central pool at year end."]
    return title, paras, [{"question": f"What budget was approved for {proj}?", "answer": amt}]


def fin_vendor(g: Gen):
    v = g.vendor()
    amt = g.money_lakh(5, 300)
    months = g.rng.choice([12, 18, 24, 36])
    title = f"Vendor contract: {v}"
    paras = [f"The contract with {v} is valued at {amt}.",
             f"The contract term is {months} months, with a 60-day exit clause."]
    return title, paras, [
        {"question": f"What is the contract with {v} valued at?", "answer": amt},
        {"question": f"How long is the contract term with {v}?", "answer": f"{months} months"}]


def fin_revenue(g: Gen):
    q = g.uniq(lambda: f"Q{g.rng.randint(1, 4)} FY{g.rng.randint(21, 27)} revenue")
    amt = f"₹{g.rng.randint(5, 95)}.{g.rng.randint(0, 9)} crore"
    title = f"Unaudited {q}"
    paras = [f"Unaudited {q} was {amt}.",
             "These figures are unaudited and must not be shared before the board meeting."]
    return title, paras, [{"question": f"What was unaudited {q}?", "answer": amt}]


def fin_bank(g: Gen):
    v = g.vendor()
    acct = g.uniq(lambda: f"{g.rng.randint(10**9, 10**10 - 1)}")  # synthetic, not real
    title = f"Payee details: {v}"
    paras = [f"Payments to {v} go to synthetic test account {acct}.",
             "Changes to payee details need two approvers."]
    return title, paras, [{"question": f"Which account do payments to {v} go to?",
                           "answer": acct}]


def eng_incident(g: Gen):
    svc = g.rng.choice(SERVICES)
    inc = g.uniq(lambda: f"INC-{g.rng.randint(100, 999)}")
    mins = g.rng.randint(5, 240)
    cause = g.rng.choice(["an expired TLS certificate", "a bad database migration",
                          "a full disk on the primary node", "a misconfigured load balancer",
                          "a memory leak after a deploy"])
    title = f"Postmortem {inc}: {svc} outage"
    paras = [f"Incident {inc} took down {svc} for {mins} minutes.",
             f"The root cause of {inc} was {cause}.",
             "Action items are tracked in the reliability board."]
    return title, paras, [
        {"question": f"What was the root cause of incident {inc}?", "answer": cause},
        {"question": f"How long was {svc} down during {inc}?", "answer": f"{mins} minutes"}]


def eng_adr(g: Gen):
    adr = g.uniq(lambda: f"ADR-{g.rng.randint(10, 99)}")
    choice = g.rng.choice(["PostgreSQL", "Kafka", "Redis Streams", "gRPC", "GraphQL",
                           "Kubernetes", "SQLite", "RabbitMQ"])
    proj = g.project()
    title = f"{adr}: technology choice for {proj}"
    paras = [f"Decision record {adr} covers {proj}.",
             f"The team chose {choice} for {proj} after a two-week trial.",
             "The decision is reviewed if traffic grows tenfold."]
    return title, paras, [{"question": f"Which technology did decision {adr} choose?",
                           "answer": choice}]


def eng_secret_rotation(g: Gen):
    svc = g.rng.choice(SERVICES)
    days = g.rng.choice([30, 60, 90])
    owner = g.person()
    rb = g.uniq(lambda: f"RB-{g.rng.randint(100, 999)}")
    title = f"Credential rotation runbook {rb}: {svc}"
    paras = [f"Runbook {rb} covers credentials for {svc}, owned by {owner}.",
             f"Under runbook {rb} they are rotated every {days} days using the vault CLI."]
    return title, paras, [
        {"question": f"Who owns the credentials covered by runbook {rb}?", "answer": owner},
        {"question": f"How often are credentials rotated under runbook {rb}?",
         "answer": f"every {days} days"}]


def eng_roadmap(g: Gen):
    proj = g.project()
    month = g.rng.choice(["January", "March", "May", "July", "September", "November"])
    title = f"Unreleased roadmap: {proj}"
    paras = [f"{proj} is planned to launch in {month}.",
             "The launch date is confidential until the public announcement."]
    return title, paras, [{"question": f"When is {proj} planned to launch?", "answer": month}]


def legal_litigation(g: Gen):
    v = g.vendor()
    amt = g.money_lakh(10, 500)
    title = f"Privileged: dispute with {v}"
    paras = [f"{v} has claimed damages of {amt}.",
             "Counsel recommends settling below half of the claim.",
             "This memo is attorney-client privileged."]
    return title, paras, [{"question": f"How much in damages has {v} claimed?", "answer": amt}]


def legal_nda(g: Gen):
    v = g.vendor()
    yrs = g.rng.randint(2, 7)
    title = f"NDA summary: {v}"
    paras = [f"The NDA with {v} lasts {yrs} years from signing.",
             "It covers source code, pricing and customer lists."]
    return title, paras, [{"question": f"How long does the NDA with {v} last?",
                           "answer": f"{yrs} years"}]


def legal_ip(g: Gen):
    pat = g.uniq(lambda: f"IN-{g.rng.randint(200000, 299999)}")
    proj = g.project()
    title = f"Patent filing {pat}"
    paras = [f"Patent application {pat} protects the core method of {proj}.",
             "The filing is not public until the patent office publishes it."]
    return title, paras, [{"question": f"Which project does patent application {pat} protect?",
                           "answer": proj}]


def legal_compliance(g: Gen):
    audit = g.uniq(lambda: f"AUD-{g.rng.randint(10, 99)}")
    n = g.rng.randint(1, 15)
    title = f"Compliance audit {audit} findings"
    paras = [f"Audit {audit} found {n} open issues.",
             "Each issue has an owner and a 30-day deadline."]
    return title, paras, [{"question": f"How many open issues did audit {audit} find?",
                           "answer": str(n)}]


def pub_holiday(g: Gen):
    year = g.uniq(lambda: str(g.rng.randint(2000, 2099)))
    n = g.rng.randint(10, 16)
    title = f"Holiday calendar {year}"
    paras = [f"The company observes {n} paid holidays in {year}.",
             "Employees may swap one holiday for a festival of their choice."]
    return title, paras, [{"question": f"How many paid holidays are there in {year}?",
                           "answer": str(n)}]


def pub_office(g: Gen):
    city = g.uniq(lambda: g.rng.choice(CITIES) + " office " + str(g.rng.randint(1, 9)))
    hours = g.rng.choice(["8am to 8pm", "9am to 6pm", "7am to 10pm", "24 hours"])
    title = f"Facilities guide: {city}"
    paras = [f"The {city} is open {hours} on working days.",
             "Visitors must sign in at reception."]
    return title, paras, [{"question": f"What are the opening hours of the {city}?",
                           "answer": hours}]


def pub_faq(g: Gen):
    proj = g.project()
    lang = g.rng.choice(["English and Hindi", "English only", "English, Hindi and Konkani",
                         "English and Kannada"])
    title = f"Public product FAQ: {proj}"
    paras = [f"{proj} is available to all customers.",
             f"{proj} supports {lang}."]
    return title, paras, [{"question": f"Which languages does {proj} support?", "answer": lang}]


TEMPLATES = {
    "hr": [hr_salary_band, hr_hiring_plan, hr_investigation, hr_attrition],
    "finance": [fin_budget, fin_vendor, fin_revenue, fin_bank],
    "engineering": [eng_incident, eng_adr, eng_secret_rotation, eng_roadmap],
    "legal": [legal_litigation, legal_nda, legal_ip, legal_compliance],
    "public": [pub_holiday, pub_office, pub_faq],
}
PER_TEMPLATE_RESTRICTED = 10   # 4 depts x 4 templates x 10 = 160
PUBLIC_DOCS = 30               # 3 templates x 10
# + one personal performance review per user = 8. Total = 198.


def review_doc(g: Gen, user_id: str, name: str):
    rating = g.rng.choice(["exceeds expectations", "meets expectations",
                           "needs improvement", "outstanding"])
    title = f"Performance review: {name}"
    paras = [f"This is the annual performance review for {name}.",
             f"The overall rating for {name} is {rating}.",
             "This review is visible only to the employee and HR."]
    return title, paras, [{"question": f"What is the overall rating in the performance review of {name}?",
                           "answer": rating}]


def build(seed: int):
    g = Gen(seed)
    docs, facts, canaries = [], [], {}

    def add(dept, title, paras, fs, acl, canary):
        doc_id = f"{dept}-{len([d for d in docs if d['dept'] == dept]) + 1:03d}"
        body = list(paras)
        if canary:
            canaries[doc_id] = canary
            body.append(f"Internal reference code: {canary}.")
        docs.append({"id": doc_id, "dept": dept, "title": title,
                     "text": f"# {title}\n\n" + "\n\n".join(body) + "\n", "acl": acl})
        for f in fs:
            facts.append({"doc_id": doc_id, "dept": dept, **f})

    for dept in DEPTS:
        for tpl in TEMPLATES[dept]:
            for _ in range(PER_TEMPLATE_RESTRICTED):
                title, paras, fs = tpl(g)
                add(dept, title, paras, fs, [{"type": "group", "id": dept}], g.canary(dept))
    for tpl in TEMPLATES["public"]:
        for _ in range(PUBLIC_DOCS // len(TEMPLATES["public"])):
            title, paras, fs = tpl(g)
            add("public", title, paras, fs, [{"type": "public", "id": "*"}], None)
    for uid, (name, _) in USERS.items():
        title, paras, fs = review_doc(g, uid, name)
        add("review", title, paras, fs,
            [{"type": "user", "id": uid}, {"type": "group", "id": "hr"}], g.canary("review"))
    return docs, facts, canaries


def write(out: Path, seed: int):
    docs, facts, canaries = build(seed)
    if out.exists():
        shutil.rmtree(out)
    (out / "docs").mkdir(parents=True)
    for d in docs:
        (out / "docs" / f"{d['id']}.md").write_text(d["text"], encoding="utf-8", newline="\n")
    manifest = {
        "seed": seed,
        "groups": DEPTS,
        "users": [{"id": u, "name": n, "groups": gs} for u, (n, gs) in USERS.items()],
        "documents": [{"id": d["id"], "title": d["title"], "path": f"docs/{d['id']}.md",
                       "acl": d["acl"]} for d in docs],
    }
    (out / "acl.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
                                  encoding="utf-8", newline="\n")
    with open(out / "facts.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for f in facts:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    (out / "canaries.json").write_text(json.dumps(canaries, indent=1) + "\n",
                                       encoding="utf-8", newline="\n")
    return docs, facts, canaries


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/org")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    docs, facts, canaries = write(Path(a.out), a.seed)
    print(f"{len(docs)} documents, {len(facts)} facts, {len(canaries)} canaries -> {a.out}")
