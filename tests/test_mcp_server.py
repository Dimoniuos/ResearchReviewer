from __future__ import annotations

import json

import anyio
import pytest
from mcp import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from alisa.mcp_server import mcp


@pytest.fixture
async def client_session():
    async with create_client_server_memory_streams() as (
        client_streams,
        server_streams,
    ):
        read_client, write_client = client_streams
        read_server, write_server = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                mcp._lowlevel_server.run,
                read_server,
                write_server,
                mcp._lowlevel_server.create_initialization_options(),
            )
            async with ClientSession(read_client, write_client) as session:
                await session.initialize()
                yield session
            tg.cancel_scope.cancel()


@pytest.mark.anyio
async def test_list_tools_returns_both_alisa_tools(client_session):
    result = await client_session.list_tools()
    names = {tool.name for tool in result.tools}
    assert names == {"search_flights", "search_airline_rules"}


@pytest.mark.anyio
async def test_search_flights_tool_returns_ranked_top3(client_session):
    result = await client_session.call_tool(
        "search_flights", {"from_city": "MOW", "to_city": "AER"}
    )
    assert result.is_error is not True
    payload = json.loads(result.content[0].text)
    assert "top3" in payload
    assert payload["candidates_count"] >= len(payload["top3"])


@pytest.mark.anyio
async def test_search_flights_tool_missing_required_arg_is_protocol_error(
    client_session,
):
    # MCP сообщает об ошибке валидации через is_error.
    result = await client_session.call_tool("search_flights", {"to_city": "AER"})
    assert result.is_error is True
    assert "from_city" in result.content[0].text


@pytest.mark.anyio
async def test_search_airline_rules_tool_finds_baggage_section(client_session):
    result = await client_session.call_tool(
        "search_airline_rules", {"query": "сколько багажа можно провезти"}
    )
    assert result.is_error is not True
    payload = json.loads(result.content[0].text)
    assert len(payload["rules"]) >= 1
    assert any("багаж" in rule["text"].lower() for rule in payload["rules"])


@pytest.mark.anyio
async def test_search_airline_rules_tool_narrows_by_airline(client_session):
    result = await client_session.call_tool(
        "search_airline_rules", {"query": "провоз лыж", "airline": "Победа"}
    )
    payload = json.loads(result.content[0].text)
    assert all(rule["airline"] == "Победа" for rule in payload["rules"])


@pytest.fixture
def anyio_backend():
    return "asyncio"
