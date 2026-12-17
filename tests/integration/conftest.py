import pytest_asyncio


@pytest_asyncio.fixture(autouse=True)
async def initialize_and_dispose_database_engine():
    from api.database import engine, init_db

    try:
        await init_db()
        yield
    finally:
        await engine.dispose()
