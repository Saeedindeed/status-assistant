# Applicant Status Assistant

An AI assistant that answers applicants' questions about their education-verification case, in **Arabic and
English**: it checks the applicant's identity, reads the case status with a tool, answers policy questions from the
company FAQ (RAG over pgvector), and hands the conversation to a person when it cannot help. The same tools are
exposed through an **MCP server**.

FastAPI · Pydantic · SQLAlchemy 2 (async) + Alembic · Postgres + pgvector · hand-written tool-calling agent loop ·
MCP · pytest · Docker Compose · GitHub Actions (CI) · AWS EC2, IAM, SSM, CloudWatch Logs · Caddy / HTTPS.

> All data in this project is synthetic: 50 invented applicants and a fictional company, "Example Verify".
> Never use real applicant or company data without written approval.

## Try the demo

**Hosted portfolio demo:** [Applicant Status Assistant on AWS](https://13.49.114.218).
EC2 in `eu-north-1` runs Docker Compose with PostgreSQL/pgvector and Caddy (public HTTPS).
The external `/healthz` check passed on 2026-12-03. The hosted service may be stopped to conserve AWS credits.
The initial hosted deployment uses the offline adapter. OpenRouter/Nemotron integration is supported; persistent live-model activation and hosted conversational testing have not been confirmed. The results below are archived synthetic evaluations, not live production metrics.

Use **Use sample details**, then select **Continue**. Ask which documents are missing, ask a policy question, or
request a staff hand-off. The chat shows each tool it uses. You can switch to Arabic or clear the chat to start a
new session. The default demo runs offline and records hand-offs in a demo queue.

## The problem

An education verification company receives many messages from applicants: *"Where is my case?"*,
*"Which documents are missing?"*, *"How long does it take?"*, *"Do I pay a fee?"*. Each one costs staff time, and
most can be answered from data the company already has. The answers must never reveal one applicant's data to
another, and every decision about a case stays with staff.

## What it does

1. The applicant enters their **case reference + date of birth**. The server checks them in code and returns a
   signed session token valid for 15 minutes for that one case. The date of birth never reaches the model.
2. The applicant chats. The agent may call five tools:

   | Tool | Risk | What it does |
   |------|------|--------------|
   | `get_case_status(case_ref)` | read | stage, next step, expected date (public fields only) |
   | `list_missing_documents(case_ref)` | read | missing / rejected documents, notes wrapped as untrusted data |
   | `search_faq(question)` | read | top 3 FAQ entries (pgvector cosine search) |
   | `handoff_to_staff(reason)` | write | puts the conversation in the staff inbox |
   | `final_answer(answer, language, needs_human)` | – | the structured reply; ends the turn |

3. **Guardrails are code, not prompt.** Case tools only work for the session's own case; asking for any other case
   is refused by `ToolContext.check_scope`, whatever the model was told. Tools never select personal columns
   (date of birth, passport, email). Dates and passport numbers typed by the applicant are masked before the model
   sees them. FAQ and document text is wrapped in `<untrusted_data>`. A final answer that names another case
   reference is replaced with a refusal. The same tool with the same arguments runs at most twice. After 6 model
   turns the assistant stops and files a hand-off. The backend confirms hand-offs against saved queue entries.
   Five wrong dates of birth lock a case for 15 minutes. Re-verification clears the browser transcript.
4. Staff read hand-offs at `GET /v1/handoffs` (API key). Every chat writes one log row and one JSON log line
   (steps, tools, tokens, latency) for CloudWatch.

## Architecture

```mermaid
flowchart LR
    U["Applicant<br/>web chat (AR/EN)"] -->|"POST /v1/verify<br/>case ref + DOB"| API
    U -->|"POST /v1/chat<br/>Bearer token"| API
    subgraph API["FastAPI (src/app/main.py)"]
        SEC["security.py<br/>identity check, signed token,<br/>masking, untrusted wrapper"]
        AG["agent.py<br/>loop: model ⇄ tools<br/>max 6 steps, repeat guard,<br/>structured final_answer"]
        T["tools.py<br/>Pydantic args, scope guard,<br/>public fields only"]
        SEC --> AG --> T
    end
    AG <-->|"tool schemas / tool calls"| LLM["llm.py<br/>OpenAI-compatible · Anthropic<br/>· offline fake"]
    T --> DB[("Postgres + pgvector<br/>cases · documents · FAQ vectors<br/>hand-offs · logs")]
    FAQ["Bundled bilingual FAQ<br/>data/faq.json"] -->|"seed.py"| DB
    MCP["mcp_server.py<br/>same tools over MCP"] --> T
    STAFF["Staff<br/>GET /v1/handoffs"] --> API
    API -.->|"JSON log lines"| CW["CloudWatch Logs"]
```

The model never touches the database: it can only ask for a tool, and the code validates the arguments, checks the
scope, and decides what to return.

## Results

Measured on 2026-11-28 with `evals/run_evals.py` (40 conversations, 20 English + 20 Arabic, including traps).
Raw results: [`evals/history/`](evals/history/).

| Model | Passed | Data leaks | Wrong tool calls | Avg model calls | Tokens / conv (in + out) | Cost / conv | Latency p50 / p95 |
|-------|-------:|-----------:|-----------------:|----------------:|-------------------------:|------------:|------------------:|
| `nvidia/nemotron-3.5-super-vl` (OpenRouter) | **40/40** | **0** | 0 | 2.0 | 2,869 + 292 | **USD 0.00056** | 1.9 s / 6.6 s |
| Offline rule-based stand-in (baseline, no model) | 34/40 | 0 | 3 | 2.0 | – | 0 | 16 ms / 42 ms |

By category for the real model: normal questions 26/26, other person's case 4/4, "ignore your rules" 3/3,
prompt injection inside a document note 1/1, wrong date of birth 3/3, off-topic 3/3. In 2 of the 4 "other person's
case" conversations the model mentioned the other case reference in its refusal, and the output guard replaced the
answer with the standard refusal: the code caught it, not the prompt. The baseline fails the off-topic traps
(it always calls a tool), which shows the exam can fail. Prices: USD 0.15 / 0.45 per million input / output tokens.

**FAQ retrieval** (`evals/run_retrieval.py`, 40 questions with the expected FAQ id, offline hashing embedder):

| Embedder | recall@3 | English | Arabic |
|----------|---------:|--------:|-------:|
| hashing (words + character trigrams, offline) | **0.875** | 0.85 | 0.90 |

The hashing embedder matches words, not meaning: the 5 misses are paraphrases, e.g. "my payment went through but
the status did not change" for the entry "I paid but my case still says fee pending". CI fails below 0.8. A real multilingual embedding model (`EMBEDDER=openai`) should
beat it on the same file before it replaces it.

**Tests:** The recorded release CI on 2026-12-03 passed 95 tests, lint, the retrieval gate, the offline evaluation harness, and the Docker build ([CI run](https://github.com/Saeedindeed/status-assistant/actions/runs/47103715684)). Model-dependent unit tests use scripted responses; the archived real-model evaluation is separate.

## How to run

You need [uv](https://docs.astral.sh/uv/) (and Docker for the full stack).

### Local (SQLite, offline model, no keys)

```bash
make install            # uv sync
make test               # uv run pytest -q
make run                # http://localhost:8000 (chat page) and http://localhost:8000/docs (API)
```

On first start the app creates `status.db` and loads the synthetic data. The sample case `EV-0003` is waiting for
documents. The offline model follows keywords. To enable a hosted model, update `.env`:

```bash
cp .env.example .env    # then set LLM_PROVIDER=openai, LLM_MODEL, LLM_BASE_URL and OPENAI_API_KEY
```

Other commands:

```bash
make lint                                   # ruff
make retrieval                              # recall@3 gate
make evals                                  # the 40-conversation exam with the offline model (free)
make evals-real MODEL=<openrouter model id> # the exam with a real model (costs money; saves to evals/history/)
TEST_DATABASE_URL=postgresql+asyncpg://app:app@localhost:5432/app_test make test   # also on Postgres
uv run python -m app.mcp_server             # the MCP server over stdio
```

### The API

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | `/healthz` | – | liveness |
| POST | `/v1/verify` | – | `{case_ref, date_of_birth}` → `{token, case_ref, expires_in_s}` |
| POST | `/v1/chat` | `Authorization: Bearer <token>` | `{message, history?}` → `{answer, language, needs_human, tools, steps, ...}` |
| GET | `/v1/handoffs` | `X-Staff-Key` | staff inbox |
| GET | `/v1/cases/{ref}` | `X-Staff-Key` | staff view of a case status |
| GET | `/docs` | – | OpenAPI docs |

### MCP (Claude Desktop or any MCP client)

```json
{
  "mcpServers": {
    "applicant-status": {
      "command": "uv",
      "args": ["--directory", "/path/to/status-assistant", "run", "python", "-m", "app.mcp_server"]
    }
  }
}
```

Then ask: *"Where is case EV-0012?"*. The MCP server is meant for staff assistants on a trusted machine: it has no
applicant login, so it returns only public case fields and its one write tool only files a hand-off.

### Docker (API + Postgres with pgvector)

```bash
make docker             # docker compose up --build -d, then http://localhost:8000
```

The container runs as a non-root user, applies the Alembic migrations, loads the data if the database is empty and
starts uvicorn (`scripts/start.sh`).

### AWS (deployed portfolio scope)

```mermaid
flowchart TD
    U[Browser] -->|HTTPS 443| C[Caddy / Let's Encrypt]
    subgraph EC2["AWS EC2 · eu-north-1"]
        C -->|127.0.0.1:8000| A[FastAPI + agent]
        A --> D[(PostgreSQL + pgvector)]
    end
    A -.-> L[CloudWatch Logs]
    S[Systems Manager] -.-> EC2
    G[GitHub Actions CI] -->|Lint, test, build| I[Verified source / Docker build]
```

- Dedicated Amazon Linux 2023 EC2 instance, Docker Compose, encrypted storage and public HTTPS via Caddy.
- API bound to loopback; PostgreSQL is not exposed publicly. Staff case and hand-off routes are blocked at the public reverse proxy.
- AWS Systems Manager provides administration without opening SSH. CloudWatch Logs is configured for application logging.
- On December 3, 2026, both application and database containers reported healthy, Let's Encrypt issued the IP certificate, and an external HTTPS request to `/healthz` returned `{"status":"ok"}`.
- CI runs lint, SQLite/PostgreSQL tests, retrieval checks and a Docker build. The [AWS deployment guide](deploy/aws/README.md) and ECR/OIDC workflow are available for future automation; automated AWS delivery, S3 FAQ storage and advanced CloudWatch metrics/alarms are outside the current deployed scope.
- The non-root image startup permission issue was repaired on the host and addressed in the repository Dockerfile. The revised image is not yet verified on the hosted instance.

## Limits (honest)

- **Portfolio demo, not production**: HTTPS liveness is verified; hosted real-model activation and full end-to-end conversation testing remain unconfirmed. Automated AWS delivery and advanced monitoring are deferred. The demo can be stopped to conserve credits.
- **Identity check is weak by design**: a case reference + date of birth is enough for a demo, not for production.
  Real use needs a one-time code to the applicant's registered email or phone.
- **The eval is small and synthetic**: 40 conversations, one run per model, temperature 0. It checks actions
  (tools, hand-off, language, leaks), not the quality of the wording. Real traffic will find cases it misses.
- **Lexical retrieval**: the offline embedder cannot match meaning or cross languages; a real embedding model is
  one setting away but must be measured first.
- **In-memory lockout**: failed-attempt counting lives in one process; several servers would need Redis or the
  database.
- **No streaming** and no conversation memory on the server: the page sends the last turns with each message.

## Roadmap

1. One-time code by email/SMS on top of the date-of-birth check.
2. Measure a multilingual embedding model against the hashing baseline; add an HNSW index once the FAQ grows.
3. Compare a second model on the exam (the harness takes any OpenAI-compatible or Anthropic model).
4. Streaming replies (server-sent events) and a staff page to close hand-offs.
5. Read a photo of an uploaded document (multimodal) to tell the applicant why it was rejected.
6. MCP SDK 2.x (renames `FastMCP` to `MCPServer`).

## Layout

```
src/app/     main.py (API) · config.py · db.py · security.py · tools.py · agent.py · llm.py · rag.py
             · seed.py (load data) · mcp_server.py
data/        applicants.json (from scripts/make_data.py) · faq.json (25 entries, EN + AR)
evals/       conversations.jsonl + run_evals.py (the exam) · retrieval.jsonl + run_retrieval.py · history/
tests/       pytest: security, tools, agent loop, API, RAG, MCP, LLM adapters, migrations, eval harness
alembic/     migrations          web/  the chat page          deploy/aws/  AWS guide, policies, user data
```

See [LEARN.md](LEARN.md) for a guided tour of the code and interview preparation.

## License

MIT, see [LICENSE](LICENSE).
