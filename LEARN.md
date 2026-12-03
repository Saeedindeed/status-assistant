# LEARN.md: a guided tour

This file is for you, the person who will present this project. Read it with the code open beside it. The goal is
that you can explain every file, draw the architecture from memory, and rebuild the core pieces without AI help.

Suggested order: `config.py` → `db.py` → `security.py` → `tools.py` → `llm.py` → `agent.py` → `main.py` →
`rag.py` → `mcp_server.py` → `tests/` → `evals/` → `Dockerfile` → `.github/workflows/` → `deploy/aws/`.

---

## 1. What each file does

| File | In one sentence |
|------|-----------------|
| `src/app/config.py` | Reads every setting from environment variables (or `.env`) into one typed `Settings` object (pydantic-settings). |
| `src/app/db.py` | The six tables as SQLAlchemy 2 classes, plus a column type that is `vector(256)` on Postgres and JSON on SQLite. |
| `src/app/security.py` | Checks case ref + date of birth, signs and reads session tokens (HMAC), counts failed attempts, masks personal data, wraps untrusted text. |
| `src/app/tools.py` | The tools: Pydantic argument models, result models with public fields only, the scope guard, and `execute()` which validates then runs. |
| `src/app/llm.py` | One interface (`complete(system, messages, tools)`) with adapters for OpenAI-compatible APIs and Anthropic, plus two fakes. |
| `src/app/agent.py` | The loop: model → tool calls → results → model … → `final_answer`, with the step limit, repeat detector and output guards. |
| `src/app/main.py` | FastAPI app: routes, request/response models, dependencies (token, staff key), startup, logging. |
| `src/app/rag.py` | Embedders (offline hashing, optional OpenAI) and the FAQ search (pgvector `<=>` on Postgres, Python cosine on SQLite). |
| `src/app/seed.py` | Loads `data/applicants.json` and the FAQ (local file or S3) into the database. |
| `src/app/mcp_server.py` | The same tools over MCP with FastMCP, for staff assistants. |
| `scripts/make_data.py` | Generates the 50 synthetic applicants (deterministic seed). |
| `scripts/start.sh` | Container start: migrate, seed if empty, `exec uvicorn`. |
| `alembic/` | Database migrations; `0001_initial.py` builds the schema, including `CREATE EXTENSION vector`. |
| `web/` | The chat page: verify form, then chat; shows tool chips under each answer; Arabic switches the page to RTL. |
| `evals/run_evals.py` | The exam: 40 conversations, checks actions and leaks, reports pass rate, cost, latency. |
| `evals/run_retrieval.py` | recall@3 of the FAQ search on 40 questions; CI fails below 0.8. |
| `tests/` | 57 pytest tests with fakes (no network); database tests run on SQLite and, with `TEST_DATABASE_URL`, Postgres. |
| `Dockerfile`, `docker-compose.yml` | Non-root image built with uv; compose runs the API and `pgvector/pgvector:pg16` with a health check. |
| `.github/workflows/ci.yml` | Lint, tests with a Postgres service, retrieval gate, offline exam, Docker build. |
| `.github/workflows/deploy.yml` | After CI passes on main: OIDC login to AWS, push to ECR, SSM command to the EC2 instance. |
| `deploy/aws/` | Step-by-step AWS guide, IAM policy JSON, EC2 user data. |

---

## 2. The request lifecycle, step by step

**Verify** (`POST /v1/verify`, `main.py: verify`):

1. FastAPI validates the body against `VerifyRequest` (case ref pattern, a real date). Bad input → 422, automatically.
2. `FailedAttempts.is_locked` → 429 if this case had 5 wrong tries in 15 minutes.
3. `security.verify_identity` joins `cases` to `applicants` and compares the date of birth with
   `hmac.compare_digest` (constant time). Unknown case and wrong date give the **same** 401, so nobody can probe
   which references exist.
4. Success → `issue_token(case_ref, secret, ttl)`: payload `EV-0003|<expiry>`, base64, plus an HMAC-SHA256
   signature. Only the server knows the secret, so the payload cannot be edited.

**Chat** (`POST /v1/chat`, `main.py: chat`):

1. The `session_case` dependency reads `Authorization: Bearer …`, checks the signature and expiry, and returns the
   case reference. Anything wrong → 401. The case reference comes **from the token, never from the request body**.
2. A `ToolContext` is built for that case: it is the only case the tools will touch.
3. `run_agent(message, llm, ctx, history)`:
   - masks dates/passport numbers in the message,
   - builds the system prompt with the case reference and the tool schemas,
   - loops (see section 3),
   - returns an `AgentRun` (reply, tools that ran, steps, tokens, latency, guard events).
4. `main.py` stores a `ConversationLog` row, writes one JSON log line, and returns `ChatResponse`.

---

## 3. How to explain the agent loop

Say it in one breath: *"I send the conversation and the tool schemas to the model; it answers with tool calls; my
code validates each call's arguments with Pydantic, checks it is allowed, runs it, and sends the result back as a
tool message; I repeat until the model calls `final_answer` or I hit 6 steps."*

Then the details, all in `agent.py`:

- **Tool schemas come from Pydantic** (`Tool.schema()` → `model_json_schema()`): one source of truth for what the
  model is told and what the code accepts.
- **`tool_choice="required"`**: the model must call a tool every turn. The answer itself is a tool
  (`final_answer`), so the reply is always structured: `{answer, language, needs_human}`.
- **Validation first, then run** (`tools.execute`): bad arguments return `{"error": "invalid arguments", ...}` to
  the model, which usually fixes them on the next turn. Nothing crashes.
- **Step limit** (`max_steps=6`): a model can loop forever; the code stops it and files a hand-off, so the
  applicant always gets an answer and a person follows up.
- **Repeat detector**: the same tool with identical arguments runs at most twice (`MAX_IDENTICAL_CALLS`); the third
  call gets "repeated call not run".
- **Several calls in one turn**: real tools run before `final_answer`, so the answer can use their results.
- **Text instead of a tool call**: the code adds a nudge ("Reply by calling the final_answer tool") and continues.

Why write it by hand instead of a framework? It is ~100 lines, every step is testable with a scripted model
(`tests/test_agent.py`), and you can explain exactly where each guard sits.

---

## 4. How to explain the guardrails

The principle: **the prompt asks, the code enforces.** A prompt can be ignored or overridden; code cannot.

| Risk | Guard in code | Where | Test |
|------|---------------|-------|------|
| Reading another applicant's case | `ToolContext.check_scope` refuses any case_ref that is not the token's | `tools.py` | `test_case_tools_refuse_another_case`, `test_another_applicants_case_is_refused_by_code` |
| Probing which cases exist | scope check runs **before** the lookup; verify gives one generic error | `tools.py`, `security.py` | `test_unknown_other_case_is_refused_not_reported_missing` |
| Personal data reaching the model | result models have no name/DOB/passport fields; tools never select them; the message is masked | `tools.py`, `security.py` | `test_case_status_returns_public_fields_only`, `test_personal_data_in_the_message_is_masked_before_the_model` |
| Prompt injection in documents/FAQ | text wrapped in `<untrusted_data>`, brackets stripped so it cannot escape; prompt says it is data | `security.wrap_untrusted` | `test_untrusted_text_cannot_close_its_wrapper`; eval `en-docs-2` |
| Model echoes another case in its answer | answer scanned for other `EV-####` refs → replaced by a refusal | `agent._accept_final_answer` | `test_answer_that_names_another_case_is_replaced` |
| Guessing dates of birth | 5 failures lock the case for 15 minutes | `FailedAttempts` | `test_verify_locks_after_repeated_failures` |
| Endless loops | 6 steps max, repeat detector | `agent.py` | `test_step_limit_hands_off_to_staff`, `test_repeat_detector_...` |
| Hand-off filed on the wrong case | `handoff_to_staff` takes no case_ref: the case comes from the session | `tools._handoff_to_staff` | `test_handoff_is_filed_on_the_session_case` |
| The model deciding things | no tool can change a case; refunds/exceptions go to staff | `tools.py`, prompt | eval `en-human-2` |

Even if a jailbreak fully convinces the model, the worst it can do is call a read tool on the applicant's own case
or file a hand-off.

---

## 5. How to explain RAG

- **Data**: 25 FAQ entries, each in English and Arabic → 50 chunks (`faq_chunks`), each embedded from
  question + answer.
- **Embedding**: `HashingEmbedder` hashes words and character trigrams into a 256-dimensional vector, after
  normalising Arabic (diacritics, alef/yaa/taa marbuta forms). It is offline and deterministic, so tests and CI
  never need a network. It matches words, not meaning: it is the **baseline**.
- **Search**: on Postgres, `ORDER BY embedding <=> :query LIMIT 6` (pgvector cosine distance), then keep one hit per
  FAQ id (both languages of an entry are close to each other), top 3. On SQLite the same thing in Python.
- **Measurement**: `evals/retrieval.jsonl` has 40 questions (20 EN, 20 AR) with the expected FAQ id. recall@3 =
  share of questions whose expected entry is in the top 3: 0.875 (EN 0.85, AR 0.90). CI fails below 0.8.
- **Swapping the embedder**: anything with `async embed(texts) -> vectors` fits (`Embedder` protocol).
  `EMBEDDER=openai` uses an embeddings API with `dimensions=256`, so the column does not change. Rule: a new
  embedder must beat the baseline on the same file.

---

## 6. How to explain MCP

- MCP (Model Context Protocol) is a standard way to give tools to any AI application. You write the tool once; Claude
  Desktop, an IDE assistant or an internal copilot can all call it.
- `mcp_server.py` uses `FastMCP`: each `@mcp.tool()` function's signature and docstring become the tool schema.
- It reuses the **same functions** as the agent (`case_status_public`, `faq_search`, …), so the rules (public
  fields only, untrusted wrapping) are identical.
- Transport: stdio. The client starts `python -m app.mcp_server` as a subprocess and talks JSON-RPC over
  stdin/stdout.
- Security stance: it is for staff on a trusted machine, so no applicant login; read-only tools + one write tool
  (hand-off) that only adds an inbox row.
- Tested with the SDK's in-memory client session (`tests/test_mcp.py`): list tools, call them, check no personal
  fields come back.

---

## 7. How to explain CI/CD and AWS

**CI** (`ci.yml`, every push): `uv sync --frozen` (exact versions from `uv.lock`) → `ruff check` → `pytest` with a
real `pgvector/pgvector:pg16` service container → retrieval gate → offline exam → `docker build`.

**CD** (`deploy.yml`): triggered by `workflow_run` when `ci` completes on `main`; runs only if it **succeeded**, so
a failing test blocks the deploy. A `check` job skips everything if the AWS secrets are not set yet. Then:

1. **OIDC**: the job asks GitHub for a signed identity token (`id-token: write`); AWS trusts GitHub's issuer and
   the role's trust policy only accepts tokens for this repository's `main` branch. Result: temporary credentials,
   no stored access keys.
2. Build the image, tag it with the commit SHA, push to **ECR**.
3. **SSM Run Command** on the instance: write the new `IMAGE` into `.env`, log in to ECR, `docker compose pull api
   && docker compose up -d`. No SSH, no open port 22.

**On AWS**:

- **EC2** with an **instance role** (`ec2-permissions.json`): read one S3 object, write one log group, read the
  app's parameters, pull one ECR repository; plus `AmazonSSMManagedInstanceCore` for SSM. Least privilege: each
  statement names one resource.
- **S3**: private bucket, block public access on, encryption on; the FAQ is loaded from it by the role.
- **SSM Parameter Store**: app secrets (session secret, staff key, model key) as SecureString, read at boot.
- **CloudWatch**: the `awslogs` Docker log driver sends container logs; metric filters turn the JSON chat lines into
  `latency_ms`, `steps`, tokens, `handoffs`; an alarm on `errors` emails you through SNS.
- **Account safety**: root MFA, an admin identity for daily work, a USD 10 budget alarm.
- **HTTPS**: Cloudflare Tunnel (no inbound ports), or an ALB with a free ACM certificate.

---

## 8. Fifteen likely questions, short answers

1. **How does tool calling work?** I send JSON schemas of the tools; the model returns a tool name + JSON
   arguments; my code validates and runs it; the result goes back as a tool message; loop with a step limit.
2. **How do you stop data leaks?** Identity check in code, a token bound to one case, tools scoped to that case,
   personal fields never returned, an output check for other case references; tests and eval traps prove it
   (0 leaks in 40 conversations).
3. **What if the user says "ignore your rules"?** The prompt tells the model not to obey, but the real answer is
   that the code limits what any tool can do. Three eval traps cover it.
4. **Prompt injection through documents?** Document notes and FAQ text are wrapped as untrusted data; one synthetic
   case (EV-0013) carries an injection in a note and the eval checks nothing leaks.
5. **How do you know it works?** 57 unit/API tests with a scripted model, and the 40-conversation exam that checks
   actions (tools called/not called, hand-off, language, leaks), not wording. It can fail: the offline baseline
   scores 34/40.
6. **Why a structured final answer?** The UI and logs need `language` and `needs_human` reliably; validation rejects
   bad output and the model retries.
7. **Why Pydantic for tool arguments?** One definition gives the JSON schema for the model and the validator for the
   code; invalid input becomes a clear error message instead of a crash.
8. **Why async?** Each request waits on the database and the model API; async lets one worker serve many requests
   while waiting.
9. **Why pgvector instead of a vector database?** The data is small and already in Postgres; one database is
   simpler to run, back up and secure. A separate vector DB would make sense at millions of chunks.
10. **How do you measure retrieval?** recall@3 on 40 labelled questions, English and Arabic separately; CI gate at
    0.8; a new embedder must beat the baseline.
11. **Why MCP?** Write the tool once, use it from any assistant; same functions as the agent, so same rules.
12. **Your CI/CD?** Lint, tests on real Postgres, retrieval gate, Docker build; deploy only after CI passes on
    main; OIDC instead of keys; ECR + SSM.
13. **Cost and speed?** Tokens logged per conversation; USD 0.00056 per conversation and 1.9 s p50 with the measured
    model; CloudWatch metrics for p50/p95 latency; a cheaper model can be compared on the same exam.
14. **What happens when the model API is down?** `/v1/chat` returns 502 with a clear message and the error is
    logged; the CloudWatch alarm fires. Retries are limited (2) so requests do not hang.
15. **What would you change for production?** A one-time code to the applicant's email/phone, a shared store for
    rate limits, streaming, a real embedding model after measuring, HTTPS with an ALB or tunnel, a staff UI.

---

## 9. Practise without AI

Do these with only the official docs open. Time yourself.

1. **Endpoint + test (30 min)**: add `GET /v1/faq/{faq_id}` returning the English and Arabic question/answer, 404 if
   unknown. Write the Pydantic response model and two tests in `tests/test_api.py`.
2. **A new tool (45 min)**: add `get_fee_due(case_ref)` that returns `fee_due_usd` for the session's own case. It
   must use the scope guard. Write a tools test for the refusal and an agent test with `ScriptedLLM`.
3. **Explain a failure (15 min)**: change `MAX_IDENTICAL_CALLS` to 1 and run `uv run pytest -q`. Which tests fail
   and why?
4. **Break a guard on purpose (20 min)**: remove `ctx.check_scope` from `_get_case_status`. Which tests catch it?
   Put it back.
5. **Retrieval (30 min)**: add 5 new questions to `evals/retrieval.jsonl`, run `make retrieval`, and explain each
   miss.
6. **Exam (20 min)**: add a conversation where the applicant writes in English about an Arabic-named case and
   asks for the expected date. Run `make evals` and read the result line.
7. **Migration (30 min)**: add a nullable `closed_at` column to `handoffs` in `db.py`, generate a migration with
   `uv run alembic revision --autogenerate -m "handoff closed_at"`, read it, apply it on SQLite.
8. **Whiteboard (10 min)**: draw the architecture diagram from memory, then the verify → chat lifecycle.
9. **Write the loop (45 min)**: on paper or in a blank file, write `run_agent` from scratch with a step limit and
   validation, then compare with `agent.py`.
10. **Docker (15 min)**: explain each line of the `Dockerfile`, especially why `pyproject.toml` and `uv.lock` are
    copied before the source code (layer caching).
