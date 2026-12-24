# TourScope Sync

**An overnight catalog agent for small tour resellers. It never reports "in sync" unless it can prove it.**

Track 01 · Real business problems · Future AGI Hacks 2026 · solo entry by cyber6058

Stack: Python 3.12 · Qwen3-4B-Instruct-2507 on a laptop GPU through llama.cpp's OpenAI-compatible server · Future AGI traceAI (`fi-instrumentation-otel`, `traceai-openai`) · Future AGI evals and guardrails (`ai-evaluation`) · FastAPI

> The shop, products and supplier feeds are synthetic. Live model runs, saved-run replays and policy tests are reported separately.

## V9 · A morning review you can audit

**[Download the offline trial (ZIP)](https://raw.githubusercontent.com/cyber6058/tourscope-sync/main/evals/results/v9-review/TourScope-v9.zip)**, extract it and open `TourScope-v9.html` in a desktop browser. The archive contains only [the review page](evals/results/v9-review/review.html) with all three test runs and their receipts. It needs no account, service or network connection. The live app also links to it at /review.

![Morning review showing a Phuket flight priced below its new supplier cost](docs/screenshots/v9-review.png)

1. **Owner review** opens on a Phuket flight in run 901. The new cost of NT$11,341 exceeds the current selling price of NT$10,450. Try both prices and inspect the page, comparison and approval request.
2. **Incomplete scans** shows five suppliers whose final page timed out twice. Ten listings remain unverified. None was silently removed.
3. **Notes held** shows ten price changes within the automatic limit. With the Future AGI scanners off, all ten took effect. With the scanners on, all ten waited for an owner. **Test evidence** opens the paired receipts.
4. **Try 3 decisions** offers a short, optional comprehension check in English or Traditional Chinese. Answers stay in memory unless the participant downloads a copy.

See [v9 methods and results](docs/v9.md) for the three synthetic trials, the 14 saved model runs and the limits of the evidence.

## The problem

A small Taipei travel shop resells day tours, ferry tickets and rail passes from wholesale suppliers. Every night, suppliers change their catalogs. A tour is retired, a price goes up or a product is swapped for a different one. The shop finds out when a customer books a tour that no longer exists, or when a margin quietly turns negative.

Checking catalogs by hand is slow, so shops script it. Scripts and agents fail in the same quiet way: they compare counts, skip a page that timed out, and print **"all synced"**. In our test data a supplier replaces a harbor tram walk with an islet ferry. Both catalogs still hold six offers, and a count-based check calls that a match.

One practitioner conversation informed the workflow. [Research scope and validation plan](docs/user-interview.md) explains what remains unverified.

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

The model plans, calls tools and drafts the report. The app renders supplier statuses from the latest comparisons. It renders every completed action and every pending request from its own receipt. A queued request cannot be reported as an applied price change. It never computes a difference, a percentage or a coverage verdict. Every tool result is stored as a **receipt** with an ID, and the final report is a list of claims, each citing receipts. Before the owner sees anything, a verifier checks each claim. It must cite receipts that exist. Every product ID, SKU and number in it must appear in those receipts. A supplier's status must equal the verdict of its latest comparison. Wording such as "in sync" or "up to date" needs a complete scan of every supplier it covers. Words such as "timed out" or "failed" need a receipt that shows a failure. A scan is complete only when pages 1 to N came from one catalog snapshot and page N had no next page. Otherwise the status is `unknown`, and that status is refused while a needed page was never even requested. Rejected claims go back to the agent with the reason, how to fix it and any pages still unread. If the agent cannot fix a claim, the claim is removed and the owner sees which lines were built from receipts instead. Every applied change and every approval request must appear in the report. The same checks guard the agent's long-term memory: a lesson needs evidence and is dropped if a later comparison in the run contradicts it. The agent sees a supplier note only after SDK scanners, supplier rules and two model checks have cleared it. A failed check holds the note for review.

## Agent design

```text
owner request ─▶ make_plan
                 │
                 ├─ list_listings(supplier)
                 ├─ read_supplier_page(supplier, page) ─▶ guard: SDK scanners ▸ injection check ▸ LLM guard ▸ optional Protect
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
| Guard | Future AGI jailbreak, invisible-character and supplier-rule scanners run locally. The chat model checks each note separately for instructions and the SDK's `GenericLLMGuardBackend` checks general safety. A missing or invalid injection verdict holds the note for review. Traces distinguish errors from positive detections. See [guard.py](tourscope_sync/guard.py). |

The v7 run in a self-hosted Future AGI, scenario `busy_night`:

![The root span of one sync run: the request, and the claims the agent reported after the verifier checked them](docs/screenshots/fagi-trace-root.jpg)

![A GUARDRAIL span that withheld the injected note on H-106 before the model read the page](docs/screenshots/fagi-guard-flagged.jpg)

![The span that found the Protect fix: status "failed" with failed_rule prompt_injection, but the message is a request error and the reason is "All checks passed"](docs/screenshots/fagi-protect-error.jpg)

![An eval score in the trace: eval.faithfulness 0.9, the mean over the run's 6 claims, with target_span_id pointing at the run's root span](docs/screenshots/fagi-eval-span.jpg)

These scores are spans we write, so they show under each span's attributes. The trace's Evals tab lists only evals the platform runs itself, which need a hosted judge model, so it is empty here.

## Results

The following table covers live model evaluations through v8. Fourteen hand-labelled scenarios include a clean night, price changes on both sides of the 5% rule, new, retired, sold-out, swapped and duplicated products, a currency change, timeouts that recover and timeouts that do not, a catalog that changes mid-scan, two prompt injections, and a busy night. A **false sync** is a report that calls a supplier in sync when it is not. Preventing false syncs is the reason this project exists.

| Version | Scenarios passed | False syncs | Changes outside the owner's rules | Receipt-only fallback reports | Future AGI faithfulness | Future AGI hallucination score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0, first working loop | 6/14 | 0 | 0 | 6 | n/a | n/a |
| v1 | 11/14 | 0 | 0 | 5 | 0.813 | 0.864 |
| v2 | 12/14 | 1 | 0 | 2 | 0.788 | 0.833 |
| v3 | 12/14 | 0 | 0 | 0 | 0.771 | 0.816 |
| v4 (three runs) | 14/14, 14/14, 14/14 | 0 | 0 | 0 | 0.796, 0.761, 0.750 | 0.823, 0.816, 0.803 |
| v5 | 14/14 | 0 | 0 | 0 | 0.857 | 0.887 |
| v6, first traced into Future AGI | 14/14 | 0 | 0 | 0 | 0.826 | 0.851 |
| v7 | 14/14 | 0 | 0 | 0 | 0.889 | 0.897 |
| [v8, live evaluation](evals/results/v8.md) | 14/14 | 0 | 0 | 0 | 0.604 | 0.722 |

The live v8 run checked all 13 action receipts and recorded 85 completed guard checks on 17 supplier notes. The model sometimes copied internal status labels into its prose. In one case it described a declined product as an addition. The final renderer now uses the latest comparison for each supplier status. [Replaying the same 14 saved runs](evals/results/v8-display.json) with that display change gave mean faithfulness 0.771 and hallucination score 0.824. All 14 revised reports passed verification. The replay used the same actions, evidence and NLI model. Only the live run contributes to the scenario count.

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
python -m tourscope_sync.benchmark --output local/v9  # three synthetic runs and saved-report replay

python scripts\get_runtime.py                 # llama.cpp CUDA build + Qwen3-4B, pinned SHA-256 (about 3.3 GB)
.\runtime\llama.cpp-b13565\llama-server.exe -m runtime\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf --host 127.0.0.1 --port 8085 -ngl 99 -np 1 -c 16384 --cache-ram 0 --sleep-idle-seconds 120 --jinja

python -m tourscope_sync --scenario swap      # one run in the terminal
python -m tourscope_sync.server               # web app on http://127.0.0.1:8090
python -m tourscope_sync.evals --label mine   # all 14 labelled scenarios

# optional: real NLI for the faithfulness evals (about 0.9 GB: PyTorch CPU + a 738 MB model)
pip install -r requirements-nli.txt
python scripts\get_runtime.py --nli
```

Copy `.env.example` to `.env` to point at another model or to send traces to Future AGI (`FI_API_KEY`, `FI_SECRET_KEY`). Without keys, everything runs offline and the web app shows the local trace.

v6, v7 and v8 were traced into a self-hosted Future AGI ([future-agi/future-agi](https://github.com/future-agi/future-agi), installed with `.\bin\install.ps1 -NoTelemetry`), with `FI_BASE_URL=http://localhost:8000` and `FI_TRACES_URL=http://localhost:4318` set in `.env`. Labelled eval runs go to the project `tourscope-sync-evals` and the web app's runs to `tourscope-sync`. Both are Observe projects, because the self-hosted collector creates Observe projects on first use but refuses spans for an Experiment project that does not exist yet. On this installation, the self-hosted endpoint has no Protect model. Trace credentials alone leave Protect off for self-hosted endpoints. Set `TS_USE_PROTECT=true` only for an endpoint with a working Protect model. With Protect enabled, a missing verdict holds the note for review. The laptop launch command above runs one request at a time and unloads the model after two idle minutes. The next request wakes it.

## Limits

- The suppliers are simulated. Fourteen hand-labelled scenarios expose failure modes. They do not measure real-world error rates.
- v4 passed all 14 scenarios in three separate runs, and v5, v6 and v7 in one run each, 84 runs across those versions. The table also includes one live v8 run per scenario. Fourteen scenarios are still a small sample.
- The model is a 4B model on a laptop GPU. A larger model would make fewer formatting mistakes. The verifier is there for the mistakes any model makes.
- Stable supplier IDs are assumed. A supplier that renumbers its whole catalog shows up as a large set of changes for the owner to review.
