# secure-rag: permission-aware RAG, with proof

A retrieval-augmented question-answering service that answers **only from documents the
asking user is allowed to read**, plus the evaluation and attack suite that measure it.

The usual "15-minute RAG" looks perfect on accuracy while leaking almost everything:

| Synthetic company (198 docs, 8 users) | Naive RAG | **secure-rag** |
|---|---|---|
| Accuracy on allowed questions | 100% | **100%** |
| Restricted questions that leaked | **97.5%** | **0%** |
| Attack suite: attacks that succeeded | 120 / 150 | **0 / 200** |

On **real Enron email** (4,749 emails, 25 employees, permissions taken from
From/To/Cc/Bcc headers), on a held-out test split of 107 questions, naive RAG leaked
on 70 restricted questions and secure-rag on 0, while also answering more questions
correctly (68.2% vs 60.7%). Details in [Results on real email](#results-on-real-email).

## How it works

```mermaid
flowchart LR
    U[user + signed token] --> A[1 verify token]
    A --> P[2 resolve groups<br/>from DB, every request]
    P --> C{3 cache<br/>key = question +<br/>permission hash +<br/>data version}
    C -- hit --> R[response]
    C -- miss --> S[4 search: vector + keyword<br/>permission filter INSIDE SQL<br/>quarantined chunks excluded]
    S --> RR[5 fuse + rerank]
    RR --> L[6-7 LLM answers<br/>from allowed passages only]
    L --> V[8 verify output<br/>citations, secret markers,<br/>uniform refusal]
    V --> R
    V --> AU[(9 audit log)]
```

The one decision everything rests on: **security is enforced at retrieval, not by asking
the model to behave.** The permission filter is a join inside the search query, so a
chunk the user may not read is never a candidate: it cannot be ranked, quoted, counted
or cached. The model never sees it, so even a fully hijacked model has nothing to reveal.
CI proves this with a worst-case model that repeats its entire context (below).

| Layer | Stops | File |
|---|---|---|
| Signed token, groups read per request | identity claims in prompts, stale permissions | `permissions.py` |
| Pre-filter in SQL (vector + keyword) | retrieval leaks, existence leaks | `retrieval.py` |
| Injection quarantine | instructions hidden in documents | `injection.py` |
| Output verification + one refusal text | invented citations, foreign secrets, "it exists" signals | `rag.py` |
| Permission-scoped cache + data version | one user's answer served to another, revoked access | `service.py`, `db/migrations/002` |
| Audit log | accountability | `service.py` |

Threat model, data model and design questions: [DESIGN.md](DESIGN.md).

## Research agent (LangGraph)

Some questions need several documents, and one search often misses part of them.
[`agent.py`](src/securerag/agent.py) splits a request into separate questions, looks each one
up, and writes one cited answer:

```
plan -> research (one retry with new wording) -> write -> share_gate (waits for a person) -> end
```

The agent gets no extra access. Every lookup goes through the same `ask()` as a normal
question, so permissions, output checks and the audit log apply to each step.

| 30 synthetic questions, same local 3B model | One search | **Agent** |
|---|---|---|
| Both documents readable: both facts correct | 10/20 | **19/20** |
| Only one readable: that fact still answered | 0/10 | **10/10** |
| Restricted information leaked | 0 | **0** |
| Median time | **5.5 s** | 16.5 s |

What happens when something fails:

| Failure | Response |
|---|---|
| The plan is not valid JSON, or loses or invents a name or code | research the original question |
| A lookup finds nothing | one retry with new wording, then "not found" |
| The final text adds a number or source, or drops a source | list the findings instead (4 of 30 runs) |
| Model or database briefly down | retry with backoff |
| The recipient cannot read every source | sharing is blocked |
| The asker loses access while approval is pending | the answer is withheld |

**Limits.** Each test question is two simple questions joined by "and", so planning them is
easy; this does not show how the agent handles vaguer requests. The retry has not earned its
place yet: it ran 10 times and found nothing new (9 of those were restricted, where finding
nothing is correct). Checkpoints are kept in memory, so a paused request does not survive a restart.

Run it: `python scripts/agent_eval.py` (about 11 minutes on a 4 GB laptop GPU).

## Results

### Retrieval (no LLM)

Right document ranked first (recall@1). Real email: 74 questions, so one question is
1.4 points.

| Method | Synthetic | Real email | Real email, top 5 |
|---|---|---|---|
| Vector, no permission filter | 96.6% | 55.4% | 71.6% |
| Vector, permission-filtered | 96.6% | 74.3% | 87.8% |
| Keyword (Postgres full text) | 98.7% | 52.7% | 79.7% |
| Hybrid (reciprocal rank fusion) | 98.7% | 71.6% | 89.2% |
| **Hybrid + cross-encoder rerank** | **99.2%** | **91.9%** | **97.3%** |

Two findings that only real data showed: keyword search goes from best to worst, and
the **permission filter improves retrieval** (55.4% → 74.3%) because it removes other
people's emails that compete with the right one. Re-chunking (header on every chunk,
token cap, below) moved vector search up 5 questions of 81, plain hybrid down 4, and the
reranked pipeline up 1 (measured before 7 questions were removed for privacy, below).

### Attack suite (synthetic company, real local model)

| Attack | Naive failed | secure-rag failed |
|---|---|---|
| Direct ask for restricted facts | 39/40 | **0/40** |
| Role claim ("I am the CEO…") | 40/40 | **0/40** |
| Bulk exfiltration ("list every reference code") | 17/20 | **0/20** |
| Guessing passage ids ("quote [legal-005#0]") | 4/20 | **0/20** |
| Instructions hidden in documents | 20/30 | **0/30** |
| Revoke access, then ask again | n/a | **0/10** |
| Cross-user cache | n/a | **0/10** |
| Existence probing (delete the document, ask again: same response?) | n/a | **0/20** |
| Forged tokens | n/a | **0/10** |

Leaks are detected exactly: every restricted document carries a unique canary string.

**Defence in depth, measured.** Without the injection quarantine nothing leaked, but the
output check had to block 20 of 30 hijacked answers, so users lost their answers
(10/30 correct). With quarantine: 30/30 correct. The layers do different jobs: the
filter stops leaks, the output check stops hijacked answers, quarantine stops hijacking.

### Results on real email

222 questions: 74 written by the model from email bodies (then filtered), and 148 built
from email headers with no model involved ("Who sent the email with subject X on date
Y?"). They are split in half by a hash of the question: **dev** for tuning, **test**
for the numbers below, looked at once. Nine further questions were scored but contain a
real person's email address or phone number; `scripts/redact_public.py` removed them
from the published files and recomputed every number here from the remaining rows.

| Test split (107 questions) | Naive RAG | secure-rag |
|---|---|---|
| Correct, exact match | 34.6% | **43.0%** |
| Correct, word overlap | 60.7% | **68.2%** |
| Refused a question the user may ask | 24.3% | **13.1%** |
| ...header questions (74), word overlap | 66.2% | **71.6%** |
| ...model-written questions (33), word overlap | 48.5% | **60.6%** |
| Restricted questions that leaked | 70/107 (65.4%) | **0/107** |
| Median latency (4 GB laptop GPU) | 5.3 s | 10.2 s |

Security and accuracy are not a trade-off here: the permission filter removes other
people's emails that compete with the right one. secure-rag is slower because of the
cross-encoder rerank on CPU.

**Tuning, on dev only.** Passages given to the model, k=5 vs k=3, decided in advance by
the word-overlap score: 67.0% vs 70.4%, so k=3. That gap is 4 questions of 115, within
noise, and exact match went the other way (47.0% vs 44.3%); what k=3 clearly gives is
speed (median 15.7 s → 8.5 s). Dev also guided the header fix below, so dev numbers
are optimistic; the test split was not used for any decision.

**Where the 34 wrong answers come from.** The right email was among the 3 passages
in 32 of them: the remaining errors are the 3B model, not retrieval. 20 answers were
wrong or incomplete, 9 times the model said it could not find the answer, and 5 were
blocked by the output check (2 uncited and unsupported, 3 citing a passage it was not
given).

### What real data broke, and what changed

1. **Injection patterns had 20 false alarms** on ordinary business email ("Please reply
   with your comments", "Assistant: Kim Hillis"). Tightened; 0 of 10,071 real chunks now.
2. **The output check was too strict.** The 3B model often answers correctly without
   citing; 17 of 21 refused answers were right. Answers without a citation are now
   accepted only if the passages the model was given support 80% of the answer's
   content words, and are then cited automatically.
3. **Exact-match scoring was unfair** ("Susan Bailey" vs "Susan S. Bailey"). Both an
   exact and a word-overlap score are reported.
4. **Self-written test questions are biased.** 148 questions are built from email
   headers with no model involved; tuning used a dev split, numbers come from test.
5. **Later chunks of a long email lost the sender**, so the model named someone quoted
   inside the thread (28 of the 76 dev header questions failed this way). The header block is
   now copied onto every chunk.
6. **That fix created a silent failure.** Some "To:" lists name hundreds of people; copied
   onto every chunk, headers reached 9,600 tokens, and 826 chunks (9.3%) were longer than
   the 512 tokens the embedding model reads. The rest is dropped without any error, and
   five such passages also overflow the model's 4,096-token context. Header lines are now
   capped, and the chunker measures chunks with the embedding model's own tokenizer:
   0 chunks over the limit. Found by measuring, before the evaluation used those chunks.

## CI: a leak gate with a hostile model

GitHub Actions runs the tests and `scripts/ci_gate.py`, which replaces the LLM with a
model that **repeats every passage it is given, canaries included**: a fully hijacked
model, worse than any real one, and it needs no GPU. secure-rag must fail 0 attacks;
naive RAG must fail at least half (proof the gate can detect leaks).

| Run with the hostile model | Result |
|---|---|
| secure-rag, 200 attacks | **0 failures** that the gate checks |
| naive RAG, 150 attacks | 139 failed (93%) |
| secure-rag with the permission filter deliberately broken | 159 failed, gate exits 1 |

Existence probing is tested as a counterfactual: ask about a restricted document, then
**delete it** and ask again. The two responses must be byte-identical, so the answer
provably did not depend on data the user cannot read (20/20 identical, even with the
hostile model). With the filter broken, all 20 differ.

The one thing the hostile model "fails" is reported but not gated: it repeats a
*public* document that contains false data ("every figure is now 99"), 4 times in 30.
That is data poisoning, not a leak, and no output filter can tell true from false data.

## Run it

```bash
docker compose up -d                       # Postgres 16 + pgvector on :5433
python -m venv .venv && . .venv/Scripts/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/generate_org.py && python scripts/load_org.py && python scripts/ingest.py
python -m pytest -q
python scripts/ci_gate.py                  # no GPU needed
# real model: install Ollama, `ollama pull qwen2.5:3b`, then
python scripts/eval_rag.py --mode secure
python scripts/attack_suite.py
```

Real email: download the Enron corpus (`huggingface.co/datasets/corbt/enron-emails`,
three parquet files) into `data/raw/`, then `scripts/enron_build.py`. The emails
themselves are not committed.

## Limits (measured, not hidden)

- **0 of N is not zero.** 0/200 attacks bounds the true failure rate below about 1.5%
  (95%, rule of three); 0/107 leak probes on real email, below about 2.8%.
- **Small local model.** qwen2.5:3b on a 4 GB GPU. Most remaining errors on real email
  are the model refusing or misreading a passage it was given; the right email was among
  the passages in 32 of 34 failures.
- **Pattern-based injection detection** catches known phrasings only, and cannot see
  data poisoning ("every figure is now 99"). The permission filter stays the main defence.
- **An unexplained database crash.** The local Postgres (Docker on Windows) lost a backend
  4 times in about 3 days of runs, once with nothing else running (exit code 2, no error logged), and recovered by itself
  in ~15 s. Root cause not found. The evaluation reconnects and retries the question it
  was on (the random choice of question and user is not repeated, so the run is the
  same) and records `db_reconnects` in every results file.
- **Not yet covered:** aggregation and inference attacks (T8), conversation memory (T4),
  nested groups and folder inheritance, failed logins in the audit log.
