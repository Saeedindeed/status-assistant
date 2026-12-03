# Short names for the commands you run most. `make help` lists them.
.PHONY: help install test lint run data evals evals-real retrieval docker docker-down

help:          ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

install:       ## install dependencies (with dev tools) from uv.lock
	uv sync

test:          ## run the test suite (SQLite; set TEST_DATABASE_URL to add Postgres)
	uv run pytest -q

lint:          ## check style and common bugs
	uv run ruff check .

run:           ## start the API with reload on http://localhost:8000
	uv run uvicorn app.main:app --reload

data:          ## regenerate data/applicants.json
	uv run python scripts/make_data.py

retrieval:     ## FAQ retrieval eval, fails below recall@3 = 0.8
	uv run python evals/run_retrieval.py --min 0.8

evals:         ## agent eval with the offline rule-based model (free)
	uv run python evals/run_evals.py

evals-real:    ## agent eval with a real model: make evals-real MODEL=<id> (costs API money)
	uv run python evals/run_evals.py --provider openai --model $(MODEL) \
		--base-url https://openrouter.ai/api/v1 --save-history

docker:        ## build and start API + Postgres
	docker compose up --build -d

docker-down:   ## stop the stack (the database volume is kept)
	docker compose down
