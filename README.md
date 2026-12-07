# Agentic UPI Fraud Investigator

A small multi-agent system that investigates flagged UPI payments the way a fraud analyst would, then hands a
short, evidence-backed case note to a **human who makes the decision**. Built with LangGraph, Google Gemini, SQLite,
pandas and NetworkX.

> **All data is synthetic.** Nothing comes from a bank, NPCI or RBI. Fraud patterns (velocity bursts, new-device
> high-value transfers, mule fan-out/fan-in, odd-hour merchants, account takeover) are *inspired by* publicly
> described UPI fraud typologies. The thresholds are illustrative, chosen by me for this dataset, not tuned on real traffic.

## The problem
Fraud teams get far more alerts than analysts can check. Each alert means pulling the user's history, the device, the
receiver and the merchant, then writing up a decision. Rules alone can't read context (a Diwali jewellery purchase and a
stolen-phone purchase can look alike), and a single LLM call would happily invent facts.

## The idea
**Tools return facts. The LLM reasons. Code checks the claims. A human decides.**

```
 flagged payment
       |
 +-----v------+   rule scorer (velocity, amount vs average, new device, odd hour, new receiver,
 | 1. TRIAGE  |   network burst) -> score 0-100.  <30 dismissed | 30-70 investigate | >70 high priority
 +-----+------+   (code decides; dismissed cases stop here)
       |
 +-----v---------+  Gemini chooses among 6 real tools (max 8 calls), reads each result, then picks the
 | 2. INVESTIGATOR|  decision-relevant facts as REFERENCES (call_id, fact_index). Code copies the real
 +-----+---------+  values from the logged tool outputs, so evidence can't be invented.
       |
 +-----v------+   writes a <=200-word note: what happened / why flagged / evidence for / evidence against /
 | 3. EXPLAINER|  labelled inferences. No verdict, no HOLD/BLOCK/ALLOW. Bullets without valid citations are dropped.
 +-----+------+
       |
 +-----v------+   re-reads agent_trace.jsonl from disk and checks every cited fact, number and side
 |  VERIFIER  |
 +-----+------+
       |
 +-----v------+   terminal approver: Confirm fraud / Not fraud (reason required) / More evidence.
 | HUMAN GATE |   High-priority cases first. Agents execute nothing.
 +------------+
```

### The tools (all read-only, all see only data *before* the flagged payment)
| Tool | Returns |
|---|---|
| `get_user_history` | normal spend, home city, devices, categories, night habits, 24h money in/out |
| `get_device_history` | device age, accounts that used it, whether they had a previous device |
| `get_receiver_history` | who pays this receiver, this sender's earlier payments to it, in order |
| `get_velocity` | counts, amounts and new receivers over 10 min / 60 min / 24h / 72h |
| `get_beneficiary_graph` | first-time person receivers, inbound crowds, money in vs out (NetworkX) |
| `get_merchant_profile` | merchant age, category, recent ticket size vs its own history |

Run by code, not chosen by the LLM: `rule_scorer` (triage) and `get_calendar_context` (festival / wedding-season dates).
Tools return numbers only, never verdicts or thresholds. The LLM links facts, e.g. "jewellery + wedding season".

### Guardrails
- **Evidence is a reference, not text.** Gemini returns `{call_id, fact_index, supports}`; code fills in tool, finding and value.
- **Numbers must be grounded.** Any number in a bullet has to appear in the cited tool output.
- **No future leakage.** Code injects the transaction timestamp (`as_of`) into every tool call.
- **Structural labels** (pass-through, mule, fan-in, fan-out, burst) are removed unless the evidence shows them.
- **Verifier** audits the finished note against the trace log (word limit, citations, facts unchanged, side, numbers, nothing executed).
- **Human gate:** nothing is applied without a typed decision; every decision is logged to `data/feedback.csv`.
- **Fallbacks:** if Gemini fails, a deterministic template note is used. Transient 503/429 errors are retried.
- Every step is logged to `logs/agent_trace.jsonl`.

## How to run
Python 3.12 recommended.
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add a free key from https://aistudio.google.com/apikey
python data/generate_data.py    # builds data/upi.db and test_cases.json (seeded, 100% synthetic)
pytest -q                       # 40 tests, no API key needed

python ui/review.py --case TC02       # investigate one case and review it as the human approver
python ui/review.py --limit 5         # review the alert queue, high priority first
python tests/run_cases.py all         # run all 38 test cases (needs the key, ~15 min)
```
Model: `gemini-3.5-flash-lite` by default; override with `GEMINI_MODEL` in `.env`.

## Example: TC02, new phone sends a large first transfer
INR 28000 from USER_902 to USER_702. **Triage 60/100, INVESTIGATE** (amount 42.5x the sender's INR 659 average +30,
device 0 days old +20, first payment to receiver +10). Gemini called `get_user_history`, `get_device_history`,
`get_receiver_history`, `get_velocity` and `get_beneficiary_graph`. The case note it produced:

> **For fraud:** amount is 42.5x the sender's 30-day average [E1]; device DEVICE_447 is 0 days old [E2].
> **Against:** home city Chennai [E3]; only 1 account on the device [E4]; only 1 transaction in 60 min [E7].
> **Inference:** a brand-new device with a transfer 42.5x the average raises strong fraud signals despite the home city [E1][E2][E3].

Verifier: 6/6 checks passed. The human then confirms or rejects. The full step-by-step log is the format in `logs/agent_trace.jsonl`.

## Results (38 synthetic test cases, `docs/accuracy_run.txt`)
15 core cases, 11 edge cases (legitimate payments that look suspicious: wedding shopping, Diwali, travel, salary,
festival sales) and 12 adversarial cases (fraud disguised as legitimate: fake grocery stores, festival cover, warmed-up
receivers, probe-then-drain).

| Measure | Result |
|---|---|
| Fraud cases that triage sent to a human | **21 / 21** |
| Alerts sent to a human that were fraud | 21 / 31 (precision 68%) |
| Legit cases dismissed by triage | 11 / 21 |
| Legit cases that reach a human | 10; **5 of them show fraud-heavy evidence** |
| Verifier failures | **0 / 38** |
| Evidence-quality check | 38 / 38 (core 15/15, edge 11/11, adversarial 12/12) |

**Read this honestly.**
- The 38/38 evidence check is lenient by design: a fraud case passes if triage escalated it and the investigator found
  at least one fraud-supporting fact; a legit case passes if it was dismissed or at least one legit-supporting fact was
  found. It shows the system surfaces the right facts, not that its judgement is right.
- The more telling numbers are triage precision (68%) and that **half of the legit cases that reach a human still look
  fraud-heavy**. The system over-flags legitimate-but-unusual payments.
- Some "legit" evidence is padding (for example "only 1 account on this device"). The verifier proves citations are
  real and unaltered, not that the model's reasoning is sound.
- I wrote the data, the rules and the test cases, and tuned prompts after seeing failures, so these results are optimistic.
- Earlier versions that output HOLD/BLOCK/ALLOW got 12-13/15 on core cases; I removed the verdict so the human decides.
- Rules-only baseline (`tests/rules_baseline.py`, score >= 30 on all ~10k transactions): 87% recall, 83% precision on synthetic data.

## Project layout
```
agents/   triage, investigator, explainer, verifier, human gate, LangGraph wiring, trace logger
tools/    6 investigation tools, rule scorer, calendar context
data/     generator, festival calendar, test_cases.json, feedback.csv (created on first decision)
ui/       review.py (terminal approver), queue.py (alert queue)
tests/    unit tests and the case runner
old/      earlier Streamlit workbench, kept for reference (not maintained)
```

## Limitations and next steps
- Synthetic data only; thresholds are illustrative; results do not say anything about real bank traffic.
- Over-flags legitimate lookalikes; evidence selection sometimes picks weak facts.
- The calendar is a small hand-written file; real merchant names/categories would give richer inferences.
- Ring detection by shared beneficiaries across accounts is not implemented.
- Not logged yet: the exact prompt text sent to Gemini and the evidence-selection step.
