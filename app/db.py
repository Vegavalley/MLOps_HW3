import json
import os

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/agent")

pool = None


async def open_pool():
    global pool
    if pool is None:
        pool = AsyncConnectionPool(DATABASE_URL, min_size=1, max_size=20, open=False,
                                   kwargs={"row_factory": dict_row, "autocommit": True})
        await pool.open(wait=True, timeout=30)
    return pool


async def close_pool():
    global pool
    if pool is not None:
        await pool.close()
        pool = None


async def init_schema():
    sql = open(os.path.join(os.path.dirname(__file__), "schema.sql"), encoding="utf-8").read()
    async with pool.connection() as conn:
        await conn.execute(sql)


async def fetch(query, *args):
    async with pool.connection() as conn:
        cur = await conn.execute(query, args)
        return await cur.fetchall()


async def fetchone(query, *args):
    async with pool.connection() as conn:
        cur = await conn.execute(query, args)
        return await cur.fetchone()


async def execute(query, *args):
    async with pool.connection() as conn:
        cur = await conn.execute(query, args)
        return cur.rowcount


def js(value):
    return Jsonb(value)


def vector_literal(vec):
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=str)
