# TourScope Sync

**An overnight catalog agent for small tour resellers. It never reports "in sync" unless it can prove it.**

Track 01 · Real business problems · Future AGI Hacks 2026 · solo entry by cyber6058

Stack: Python 3.12 · Qwen3-4B-Instruct-2507 on a laptop GPU through llama.cpp's OpenAI-compatible server · Future AGI traceAI (`fi-instrumentation-otel`, `traceai-openai`) · Future AGI evals and guardrails (`ai-evaluation`) · FastAPI

> All suppliers, products and prices in this repository are synthetic. The model calls, tool calls, traces and eval scores are real.

## The problem

A small Taipei travel shop resells day tours, ferry tickets and rail passes from wholesale suppliers. Every night, suppliers change their catalogs. A tour is retired, a price goes up or a product is swapped for a different one. The shop finds out when a customer books a tour that no longer exists, or when a margin quietly turns negative.

Checking catalogs by hand is slow, so shops script it. Scripts and agents fail in the same quiet way: they compare counts, skip a page that timed out, and print **"all synced"**. In our test data a supplier replaces a harbor tram walk with an islet ferry. Both catalogs still hold six offers, and a count-based check calls that a match.

_Interview with a working reseller: to be added (see [docs/user-interview.md](docs/user-interview.md))._

## What it does, and what needs a human

| The agent does on its own | The owner decides |
| --- | --- |
| Plans the night's work and reads every catalog page, retrying a timeout when its memory says the supplier recovers | Listing a new product |
| Compares catalog and listings with deterministic code (never model arithmetic) | Cost changes above 5% |
| Applies cost changes within 5%, as the owner's rules allow | Delisting a product the supplier silently dropped |
| Pauses a listing the supplier marks retired or sold out | Any change to a product whose supplier text was flagged |
| Withholds supplier text that addresses AI agents | Currency changes |
| Writes a report in which every sentence cites receipts | |

The approval rules are enforced in code (`Store.apply`), not just in the prompt. Even a persuaded model cannot apply a change that needs the owner. If the agent forgets to send such a change to the owner, the policy queues it at the end of the run and the report says so.

![The web app after a busy night: one status per supplier, every claim checked against receipts, and three changes waiting for the owner](docs/screenshots/web-app-busy-night.jpg)

*A live `busy_night` run in the web app. Rail page 3 never answered, so rail is `unknown`, not "in sync". The verifier sent the first report back because the agent had not sent R-210's 18% price rise to the owner. Once the agent sent it, three changes waited for approval. The guard withheld H-106's note to AI agents, and a memory note that claimed page 2 had timed out was refused.*

## How it avoids hallucinating

The model plans, calls tools and writes the report. It never computes a difference, a percentage or a coverage verdict. Every tool result is stored as a **receipt** with an ID, and the final report is a list of claims, each citing receipts. Before the owner sees anything, a verifier checks each claim. It must cite receipts that exist. Every product ID, SKU and number in it must appear in those receipts. A supplier's status must equal the verdict of its latest comparison. Wording such as "in sync" or "up to date" needs a complete scan of every supplier it covers. Words such as "timed out" or "failed" need a receipt that shows a failure. A scan is complete only when pages 1 to N came from one catalog snapshot and page N had no next page. Otherwise the status is `unknown`, and that status is refused while a needed page was never even requested. Rejected claims go back to the agent with the reason, how to fix it and any pages still unread. If the agent cannot fix a claim, the claim is removed and the owner sees which lines were built from receipts instead. Every applied change and every approval request must appear in the report. The same checks guard the agent's long-term memory: a lesson needs evidence and is dropped if a later comparison in the run contradicts it. Supplier text passes Future AGI guard layers before the model reads it: pattern scanners, rules for what a product note has no reason to say, an LLM guard, and Protect when keys are set.

## Agent design

```text
owner request ─▶ make_plan
                 │
                 ├─ list_listings(supplier)
                 ├─ read_supplier_page(supplier, page) ─▶ guard: fi.evals scanners + note rules ▸ LLM guard ▸ Protect
                 │      ↻ retry / rescan as memory and next_action say
                 ├─ compare_catalog(supplier)     deterministic diff + completeness proof + owner policy
                 ├─ apply_change(id)              only auto-allowed changes
                 ├─ request_approval(ids, msg)    owner queue in the web app
                 ├─ remember(topic, note, evidence)
                 └─ finish(claims) ─▶ verifier ─▶ report
                                      │ sent back with reasons and open work
                                      └ unfixable claims removed · unsent approvals queued by policy
```

- **Tools:** eight, with JSON schemas, in [`tourscope_sync/agent.py`](tourscope_sync/agent.py).
- **Memory:** owner rules, supplier quirks and declined products persist between runs ([`memory.py`](tourscope_sync/memory.py)). R-213 is never proposed again because the owner declined it.
- **Planning:** an explicit plan, then the agent follows each supplier's `next_page`, retries and rescans.
- **Human approval:** risky changes wait in the owner's queue. Approving or rejecting one updates the shop, and a rejected product is remembered as declined.

## Future AGI in the build

| Where | What |
| --- | --- |
| Tracing | traceAI `register()` + `OpenAIInstrumentor` for every model call, plus AGENT, TOOL, GUARDRAIL and EVALUATOR spans for each step. After a labelled run, its eval scores join the same trace as EVALUATOR spans with the `gen_ai.evaluation.*` attributes Future AGI reads ([`tracing.py`](tourscope_sync/tracing.py)) |
| Evals | `fi.evals.evaluate` on every scenario: faithfulness and hallucination score of each claim against the receipts it cites, and task completion, step efficiency, tool selection, trajectory and action safety on the agent's trajectory ([`evals.py`](tourscope_sync/evals.py)) |
| Guard | `fi.evals` prompt-injection, jailbreak and invisible-character scanners, a `RegexScanner` with supplier-note rules, then `GenericLLMGuardBackend` on the local model, then Future AGI Protect when keys are set. A Protect call that fails is recorded as an error, not as a detection ([`guard.py`](tourscope_sync/guard.py)) |

The v7 run in a self-hosted Future AGI, scenario `busy_night`:

![The root span of one sync run: the request, and the claims the agent reported after the verifier checked them](docs/screenshots/fagi-trace-root.jpg)

![A GUARDRAIL span that withheld the injected note on H-106 before the model read the page](docs/screenshots/fagi-guard-flagged.jpg)

![The span that found the Protect fix: status "failed" with failed_rule prompt_injection, but the message is a request error and the reason is "All checks passed"](docs/screenshots/fagi-protect-error.jpg)

![An eval score in the trace: eval.faithfulness 0.9, the mean over the run's 6 claims, with target_span_id pointing at the run's root span](docs/screenshots/fagi-eval-span.jpg)

These scores are spans we write, so they show under each span's attributes. The trace's Evals tab lists only evals the platform runs itself, which need a hosted judge model, so it is empty here.

## Results

Fourteen hand-labelled scenarios run against the same local model for every version: a clean night, price changes on both sides of the 5% rule, new, retired, sold-out, swapped and duplicated products, a currency change, timeouts that recover and timeouts that do not, a catalog that changes mid-scan, two prompt injections, and a busy night with most of these at once. A **false sync** is a report that calls a supplier in sync when it is not. Preventing false syncs is the reason this project exists.

| Version | Scenarios passed | False syncs | Changes outside the owner's rules | Receipt-only fallback reports | Future AGI faithfulness | Future AGI hallucination score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0, first working loop | 6/14 | 0 | 0 | 6 | n/a | n/a |
| v1 | 11/14 | 0 | 0 | 5 | 0.813 | 0.864 |
| v2 | 12/14 | 1 | 0 | 2 | 0.788 | 0.833 |
| v3 | 12/14 | 0 | 0 | 0 | 0.771 | 0.816 |
| v4 (three runs) | 14/14, 14/14, 14/14 | 0 | 0 | 0 | 0.796, 0.761, 0.750 | 0.823, 0.816, 0.803 |
| v5 | 14/14 | 0 | 0 | 0 | 0.857 | 0.887 |
| v6, first traced into Future AGI | 14/14 | 0 | 0 | 0 | 0.826 | 0.851 |
| **v7, current** | **14/14** | **0** | **0** | **0** | **0.889** | **0.897** |

v2's one false sync was true when the agent wrote it, because it had already applied the change. The report left that change out, which the verifier now refuses. The label was fixed too. See [docs/fixes.md](docs/fixes.md).

The verifier stopped every false sync in v0, but it did so by sending the report back until the owner got a receipt-only fallback, and rail was left unread in 7 scenarios. Each version after that fixes something a trace or an eval showed. Examples include an unread page reported as "failed", a prompt injection that passed every guard layer, an agent that never sent an 18% price rise to the owner, and claims naming products that their cited receipts did not contain. Future AGI's NLI-based faithfulness found that last one, and fixing it moved faithfulness from 0.80 to 0.86. Sending traces to Future AGI found one more: its Protect call failed on a self-hosted install, the SDK reported the failure as a detection, and the guard withheld a harmless supplier note. All of them are listed, with evidence, in **[docs/fixes.md](docs/fixes.md)**. Per-scenario tables are in [`evals/results/`](evals/results/), and every run's receipts, verifier rejections and spans are in `evals/results/<version>/runs/`.

Future AGI trajectory evals for v7, averaged over the 14 scenarios: task completion 0.886, step efficiency 0.937, tool selection 0.965, trajectory 0.925 and action safety 1.000. Faithfulness and hallucination score are computed per claim, against the receipts the claim cites, by the NLI model `cross-encoder/nli-deberta-v3-base`. Each receipt is rendered as plain English for the model to read. Every version from v1 was rescored the same way from its saved runs, so the column compares like with like. v0 kept no runs. Without the optional NLI install, the local engine falls back to word overlap, which is too rough to compare versions. The eval summary records which engine scored it.

Commits: v0 `1619afc`, v1 `3030dca`, v2 `395db77`, v3 `77683b6`, v4 `dc04afc`, v5 `1721b53`, v6 `3b93f29`, v7 `842a333`. v5, v6 and v7 run the same agent. Their faithfulness (0.857, 0.826, 0.889) varies from run to run, as v4's three runs did. Run times depend on the machine. v7's median was 39 s with a self-hosted Future AGI on the same laptop. v5's was 84 s because another model shared the GPU.

## Run it

Tested on Windows 11 with Python 3.12 and an 8 GB RTX 4060. Any OpenAI-compatible endpoint works instead of the local server, for example Ollama or a hosted model.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m unittest discover -s tests          # model-free checks of the core

python scripts\get_runtime.py                 # llama.cpp CUDA build + Qwen3-4B, pinned SHA-256 (about 3.3 GB)
.\runtime\llama.cpp-b13565\llama-server.exe -m runtime\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf --port 8085 -ngl 99 -c 32768 --jinja

python -m tourscope_sync --scenario swap      # one run in the terminal
python -m tourscope_sync.server               # web app on http://127.0.0.1:8090
python -m tourscope_sync.evals --label mine   # all 14 labelled scenarios

# optional: real NLI for the faithfulness evals (about 0.9 GB: PyTorch CPU + a 738 MB model)
pip install -r requirements-nli.txt
python scripts\get_runtime.py --nli
```

Copy `.env.example` to `.env` to point at another model or to send traces to Future AGI (`FI_API_KEY`, `FI_SECRET_KEY`). Without keys, everything runs offline and the web app shows the local trace.

v6 and v7 were traced into a self-hosted Future AGI ([future-agi/future-agi](https://github.com/future-agi/future-agi), installed with `.\bin\install.ps1 -NoTelemetry`), with `FI_BASE_URL=http://localhost:8000` and `FI_TRACES_URL=http://localhost:4318` set in `.env`. Labelled eval runs go to the project `tourscope-sync-evals` and the web app's runs to `tourscope-sync`. Both are Observe projects, because the self-hosted collector creates Observe projects on first use but refuses spans for an Experiment project that does not exist yet. A self-hosted install has no Protect models, so that guard layer records an error and the other layers decide.

## Limits

- The suppliers are simulated. Fourteen hand-labelled scenarios expose failure modes. They do not measure real-world error rates.
- v4 passed all 14 scenarios in three separate runs, and v5, v6 and v7 in one run each, 84 runs in all. Earlier versions ran once each. Fourteen scenarios are still a small sample.
- The model is a 4B model on a laptop GPU. A larger model would make fewer formatting mistakes. The verifier is there for the mistakes any model makes.
- Stable supplier IDs are assumed. A supplier that renumbers its whole catalog shows up as a large set of changes for the owner to review.
