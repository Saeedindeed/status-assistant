"""Alembic environment: runs migrations with the app's async engine.

    uv run alembic upgrade head                       # apply all migrations
    uv run alembic revision --autogenerate -m "..."   # write a new one after changing db.py
"""

import asyncio

from sqlalchemy.engine import Connection

from alembic import context
from app.config import get_settings
from app.db import Base, make_engine

config = context.config
target_metadata = Base.metadata


def url() -> str:
    # A URL set by code (tests) wins over the environment.
    return config.get_main_option("sqlalchemy.url") or get_settings().database_url


def run_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(url=url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def _run(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_online() -> None:
    engine = make_engine(url())
    async with engine.connect() as connection:
        await connection.run_sync(_run)
    await engine.dispose()


if context.is_offline_mode():
    run_offline()
else:
    asyncio.run(run_online())
