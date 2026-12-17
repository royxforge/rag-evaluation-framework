import sys

import pytest_asyncio


@pytest_asyncio.fixture(autouse=True)
async def dispose_database_engine():
    yield

    database_module = sys.modules.get("api.database")
    if database_module is not None:
        await database_module.engine.dispose()
