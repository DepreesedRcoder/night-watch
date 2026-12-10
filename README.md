# Night Watch — fraud rule engine

HTTP server for the Byte City AI Hackathon "Night Watch" challenge. It receives a stream of banking
events per session, compiles plain-English fraud rules into a JSON rule tree with an LLM, and returns
an APPROVE / HOLD / DECLINE decision for every money event.

## Tech stack

- **Language:** Python 3.12
- **Web framework:** FastAPI, served by uvicorn (single worker)
- **Rule compiler LLM:** Google Gemini through the `google-genai` SDK (OpenAI optional)
- **Storage:** in-memory, per session (no database)
- **Deployment:** Docker (`Dockerfile`), or any host that runs the `Procfile` command

## AI tools used

- **Claude Code (Anthropic, Claude Opus model):** used to write, test and debug the code. That
  covers the server, rule compiler, rule evaluator, features, ledger and the test suites.
- **Google Gemini (`gemini-3.5-flash` with backup models):** used at runtime, inside the API.
  It translates each plain-English fraud rule into a JSON rule tree. The tree is then checked
  against a strict schema and evaluated by plain Python code. The LLM never makes the
  approve / hold / decline decision itself.

## Credits (open-source libraries and services)

- [FastAPI](https://fastapi.tiangolo.com/) (MIT): web framework.
- [Uvicorn](https://www.uvicorn.org/) (BSD-3-Clause): ASGI server.
- [google-genai](https://github.com/googleapis/python-genai) (Apache-2.0): Google Gemini SDK.
- [Google Gemini API](https://ai.google.dev/): LLM that translates the rule text.
- [Railway](https://railway.com/): hosting.
- Python standard library (asyncio, json, datetime, re).

## Deploy

Build from the `Dockerfile`, or start with the `Procfile` command. Set `GEMINI_API_KEY` in the host's
environment / secret settings. The host must give the app a public HTTPS URL. Check it with
`GET /health`.

## Run locally

```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY = "<your key>"     # never commit this; set it in the host's secret settings
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

Always use `--workers 1`: all session state lives in memory in one process.

`GET /health` returns `{"status":"ok"}`; events go to `POST /decide`.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | — | Enables the Gemini rule compiler (google-genai). |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Primary model. |
| `GEMINI_FALLBACK_MODEL` | `gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite` | Backup models, comma-separated; `""` disables. |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | — / `gpt-4o-mini` | Alternative provider (needs `pip install openai`). |
| `RULE_COMPILE_BUDGET` | `5.7` | Seconds allowed to compile one new rule. |
| `RULE_COMPILE_HEDGE_AFTER` | `2.0` | Seconds before a backup request races a slow one. |
| `RULE_COMPILE_MAX_ATTEMPTS` | `6` | Max LLM requests per rule. |
| `RULE_COMPILE_MAX_IN_FLIGHT` | `2` | Max requests racing at once per rule. |
| `LOG_LEVEL` | `INFO` | Server log level. |

Compiled rules are cached by their text, so a rule is sent to the LLM only once per process.
The Night 0 rules are pre-loaded and need no LLM call.

## Modules

| File | Role |
|---|---|
| `main.py` | FastAPI app: `/health`, `/decide`, JSON parsing. |
| `validator.py` | Event validation and HTTP 400 error codes. |
| `session_manager.py` | Per-session ordering, gap timeout, idempotency, rule compilation. |
| `rule_compiler.py` | Plain-English rule → validated JSON rule tree (LLM + cache + retries). |
| `rule_evaluator.py` | Evaluates the rule tree against event facts; combines rule outcomes. |
| `features.py` | Computes the `f.*`, `account.*`, `txn.*` and `counterparty.*` facts. |
| `ledger.py` | Balances, holds, freezes and the 7-step decision pipeline. |

## Tests

Start the server, then:

```powershell
$env:PYTHONIOENCODING = "utf-8"
python test_night_0.py --url http://127.0.0.1:8000 --fixture Night_Watch_Night_0.json
python test_stress.py --url http://127.0.0.1:8000
python test_all_dimensions.py --url http://127.0.0.1:8000
```

## Interpretation choices

Points the spec PDFs leave open:

- When several rules match, the strongest decision wins: DECLINE > HOLD > APPROVE.
- `reason_codes` only holds reasons from matched rules whose decision equals the winning
  decision (organizer clarification); `matched_rules` still lists every matched rule.
- A duplicate delivery has the same `session_id`, `seq` and payload; only `received_at` may differ.
- `reason_codes` are de-duplicated, and `NONE` is dropped when a real reason is present.
- A rule concept with no matching fact compiles to an `unknown.*` fact. It counts as missing:
  comparisons on it are false and `is_missing` is true.
