import asyncio

from alembic.config import Config
from sqlalchemy import inspect

from alembic import command
from app.config import PROJECT_ROOT
from app.db import Base, make_engine


def test_alembic_builds_the_same_tables_as_the_models(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path}/migrated.db"
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", url)
    command.upgrade(config, "head")

    async def table_names():
        engine = make_engine(url)
        async with engine.connect() as conn:
            names = await conn.run_sync(lambda sync_conn: inspect(sync_conn).get_table_names())
        await engine.dispose()
        return set(names)

    assert asyncio.run(table_names()) == set(Base.metadata.tables) | {"alembic_version"}
    command.downgrade(config, "base")
