#!/bin/sh
# Container start: bring the database schema up to date, load the synthetic data if the database is empty,
# then serve the API. `exec` makes uvicorn PID 1, so it receives the stop signal from Docker directly.
set -e
alembic upgrade head
python -m app.seed
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers
