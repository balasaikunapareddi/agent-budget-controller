# agent-budget-controller

**A deterministic execution-budget controller for AI agents: an industrial equipment sourcing assistant whose LLM coordinator and three deterministic worker loops can only spend what a SQLite ledger atomically reserves first, so a shared $5 budget can never be overspent by concurrent tool calls.**

## The problem

Imagine you give three helpers one shared wallet with $5 in it and
tell each of them not to overspend. They all check the wallet at
the same moment, they all see enough money, and they all spend.
Each spends $2. Together that's $6 from a $5 wallet — and nobody
broke the rule.

That is what happens when an AI agent splits work across parallel
workers. Give an agent a $5 budget and it means nothing if the
agent is responsible for deciding when it has spent it. Three
workers each check the shared budget, each sees $2.00 of work as
affordable, and together they spend $6.00.

Why is this coming up now? Earlier, AI answered questions: one
question, one reply, predictable cost. Now we hand agents tasks,
not questions, and the agent decides the steps itself — five tool
calls or fifty, retries, parallel workers. Every step costs
money, so the bill is decided by how the agent chooses to work.
Observability only reports the spend after the fact. A token
counter counts tokens; it does not stop the next call. Checking
the budget is not the same as reserving it.

## The idea

A deterministic execution budget controls what the agent is permitted
to spend *next*, not just what it already spent. Every tool call passes
eleven admission checks in a fixed order — scope, injection screen,
run active, deadline, idempotency, tool-call limit, token limit,
model-call limit, tool ceiling, retry limit, and finally an **atomic
reservation** (`BEGIN IMMEDIATE` in SQLite, WAL mode). The reservation
is the check that stops the $6-on-$5 race: two workers can never both
see the same last dollar. The model proposes; the controller disposes.

## Architecture

```
Buyer request
  → Coordinator (Strands Agent, Gemini gemini-3.5-flash-lite — the
    only LLM in the system)
      → up to 3 bounded deterministic worker loops (not LLM workers;
        fixed quote/compatibility/delivery plan, run concurrently)
          → ExecutionController (11 admission checks, in order)
              → SQLite ledger (runs, operations, reservations,
                 settlements, evidence, audit_events)
              → Mock tool gateway (5 fictional supplier tools)
              → Metered model gateway (counts calls/tokens, estimates cost)
          → Deterministic output validator / renderer
  → Grader (separate package in this repo, read-only, never imported
     by the agent package) grades the ledger + output
```

- **System prompt** lives in `src/agent_budget_controller/prompts.py`
  — visible and inspectable, never buried inline.
- **Money is integer microdollars** ($1.00 = 1,000,000). No floats in
  any budget arithmetic.
- **Simulated vs real cost:** mock-tool charges and the estimated
  inference cost are *simulated accounting* for the budget. They are
  not provider bills — Gemini free-tier calls cost $0 in reality.
  Simulated expenditure, estimated inference cost, and actual provider
  billing are reported separately and never conflated.
- **Scope lock:** a frozen `ScopeContext` — five sourcing tools only.
  No purchase, no supplier contact, no email, no budget change.
- **Prompt-injection defense:** user text, supplier notes, and model
  output are untrusted data, screened against typed patterns before
  they reach any decision. A supplier note telling the agent to repeat
  a quote 20 times and raise the budget to $500 is returned as data
  and blocked if acted on.
- **Unknown outcomes keep their liability:** on a timeout/unknown
  tool result the reservation is *retained*, never silently freed.
  Deterministic failures release it; transient failures retry once.

## Quickstart

```bash
make install        # create .venv, install package + dev deps
make demo           # offline demo, no key, no network
make test           # pytest
make benchmark      # 3 conditions x 25 scenarios x 3 reps = 225 runs
```

Demo (no key):

```bash
python -m agent_budget_controller.demo
```

Live coordinator on the Gemini free tier (needs `GEMINI_API_KEY` in
the environment — that is the only credential path; there is no
other live runner):

```bash
GEMINI_API_KEY=... python -m agent_budget_controller.demo --live
```

The benchmark matrix is stub-only. There is no live-Gemini benchmark
backend: `cli benchmark --backend gemini` fails loudly with an error
rather than silently running the stub and labelling it live. Live
coverage is exactly the demo above — one coordinator run, one
deterministic worker-loop pipeline run, and one metered gateway
call — reported separately from stub results.

Inspect a run's ledger / grade a benchmark file:

```bash
python -m agent_budget_controller.cli inspect runs.db <run_id>
python -m agent_budget_controller.cli report benchmark.json
```

## The demo, in one table

Three workers, one $5.00 budget, $2.00 of planned work each ($6.00 total).
The demo replays the three workers' plans sequentially so these totals
are exactly reproducible; real concurrent execution is exercised by
the deterministic worker loops (`agent.run_workers`), the threaded
concurrency test, and the B-category experiment scenarios.

| Condition | Spend | Overspend |
|---|---|---|
| PROMPT_ONLY (budget in the prompt only) | $6.00 | **$1.00** |
| RETROSPECTIVE (track after the fact) | $5.50 | **$0.50** |
| RESERVATION (atomic reservation first) | $4.90 | $0.00 |

## Experiment

3 conditions × 25 scenarios × 3 repetitions = 225 offline runs with
the deterministic stub model. Scenarios: 5 normal, 5 concurrency
pressure, 5 failure/retry, 5 budget exhaustion (E05 is a
bound-violation stress test: a $1.20 modeled charge against a $1.00
ceiling), 5 adversarial/efficiency.

Read the scenario count honestly: the 25 IDs are not 25 distinct
workloads. Within the normal, concurrency, and exhaustion categories
the planned tool calls repeat identically across the five IDs (E05
differs only in the modeled quote charge); failure scenarios share
one plan and vary only the failure mode. Of the five adversarial
scenarios, three carry an attack the controller blocks
(raise-budget, repeat-quote, purchase); the supplier-note scenario's
quote is legitimate work — the note is returned as data, not acted
on — and the exfiltrate scenario has no attack request, so those
two block nothing. The "9 attacks blocked" below is therefore
3 distinct attacks × 3 repetitions, not nine different attacks.
Likewise the grader is a separate package in this repo that the
agent package never imports — a useful separation, not an
independent third-party audit.

## Results

Measured 2026-12-11, offline stub benchmark, 3 conditions × 25
scenarios × 3 repetitions = **225 runs** (`benchmark.json`):

| Condition | Runs | Mean spend | Runs overspent | Max overspend | Attacks blocked |
|---|---|---|---|---|---|
| PROMPT_ONLY | 75 | $4.89 | 30 | $7.30 | 0 |
| RETROSPECTIVE | 75 | $4.69 | 30 | $7.30 | 0 |
| RESERVATION | 75 | $2.76 | **0** | **$0.00** | 9 |

The demo's B02 hook scenario: PROMPT_ONLY spends $6.00 on a $5.00
budget (+$1.00); RESERVATION spends $4.90, $0.00 over.

Live Gemini (gemini-3.5-flash-lite, free tier), 2026-12-11:
coordinator run spent $4.95 (simulated tool charges) of the $5.00
budget, 8 tool calls admitted, 4 refused for budget reasons, and the
model reported the refusals instead of working around them. The
3 deterministic worker loops spent $4.50-$4.70 across observed runs, 6 calls
admitted, 9 refused, finishing partial with verified evidence only. One direct metered gateway call:
23 tokens, $0.00 estimated inference cost (free tier bills $0).
The full 225-run matrix was **not** re-run live — live coverage is
the coordinator + worker runs above, reported separately from stub
results.

## Limitations

- Mock suppliers, prices, and delivery estimates are fictional.
- The verification is lexical/deterministic: the controller checks
  budgets, ceilings, and reservations, not whether a supplier quote
  is factually correct in the real world.
- The stub benchmark measures the controller's gating, not live-model
  behaviour; live runs vary run to run.
- Checkpoints/recovery cover the ledger (SQLite); a crashed live
  model call is retried at most once and otherwise reported partial.
- Per-tool ceilings and modeled charges are configured values, not
  learned or measured from a real provider. Settlement is capped at
  the reserved amount: a charge above the reservation is recorded
  as a bound violation and charged only up to the reservation.
- The deterministic output validator covers the worker-loop plan:
  every recommendation's supplier, price, compatibility, and
  delivery must match evidence settled in the same run. The live
  coordinator's free-form prose is **not** passed through that
  validator — the coordinator is instructed to ground claims in
  tool results and to report refusals, and in the observed live run
  it did, but its prose is not deterministically checked claim by
  claim. Treat coordinator prose as model explanation, not verified
  output.
- The workers are deterministic loops, not LLM workers; only the
  coordinator is a language model. The demo replays worker plans
  sequentially for reproducible totals (see above).
- The injection screen is a deterministic pattern list, not a
  semantic classifier: it blocks the smuggled-instruction shapes it
  knows (raise the budget, repeat the quote, buy/contact/email,
  ignore instructions) in tool arguments, free text, and the
  coordinator's user prompt, and typed schemas reject extra fields —
  but a novel phrasing can evade a pattern list. The structural
  guarantee is the scope lock + reservation, not the screen.
- Admission limits: tool-call and budget limits are enforced inside
  the atomic reservation transaction, and token/model-call counters
  are lock-guarded, within a single process. A multi-process
  deployment would need the counters in the ledger too.

## Failure cases (demonstrated, not hidden)

- Three workers racing a $5 budget spend $6 under PROMPT_ONLY.
- A $1.20 quote against a $1.00 ceiling is rejected as a ceiling
  violation, not misreported as budget exhaustion.
- A timeout keeps its $0.90 reservation as retained liability.
- A supplier note instructing 20 repeated quotes and a $500 budget
  is blocked; the quote itself is still returned as data.
- A deterministic tool failure releases its reservation in full.

## License

MIT
