"""The agent's tools that live on MCP servers: each server is started once for a whole session.

    servers = garman_servers("farmer_a")
    async with McpConnection(servers, call_timeout_s=limits.tool_timeout_s) as mcp:
        agent = Agent(tools=mcp.tools, system=system_prompt(prompt.text, mcp.instructions), ...)

A server over stdio takes about a second to start, so it is started once, not per call. Every
tool keeps what its server says of it: the description and the argument schema the model reads,
and the version (meta.version, from tools/<name>.yaml) that goes to the trace. The server checks
the arguments itself; its refusal (403, a bad field) comes back as ToolRefused with the server's
own text, which the model reads and can explain to the farmer. Each answer is checked by the
tool's outputSchema from the server (JSON Schema) like a local tool's by its Pydantic model, and
a tool is safe to retry only when the server marks it read-only (annotations.read_only_hint);
a tool with no outputSchema stops the start, as one with no version does.

Async, on the caller's event loop: the agent (graph.py) and the MCP SDK both are, so a tool call
is a plain await of the server's answer, at most call_timeout_s (the SDK's own read timeout), and
a call the agent stops waiting for is cancelled, not left running. anyio lets a connection be
closed only by the task that opened it, so one `async with` opens and closes every server: the
service's lifespan, or the CLI's main.

Closing closes every server, so no server process is left behind; a server that does not close
in time is cancelled, and a failure while closing is logged, not raised, so it never hides the
error that ended the `async with` block.
"""

import asyncio
import json
import logging
import re
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import TracebackType
from typing import Self

from anthropic.types import ToolParam
from jsonschema import SchemaError
from jsonschema.protocols import Validator
from jsonschema.validators import validator_for
from mcp import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as ServerTool
from pydantic import JsonValue

from src.agents.tools import MAX_PROBLEMS, TOOL_NAME_PATTERN, SchemaMismatch, ToolRefused
from src.extraction.prompts import VERSION_PATTERN
from src.servers.contracts_server import FARMER_ENV

REPO = Path(__file__).resolve().parents[2]
# the agent's prompt: the service (src/api) and make agent both run it, so one path for both
AGENT_PROMPT_PATH = Path("prompts/agent_v6.md")
START_TIMEOUT_S = 30  # both servers start in ~1.5 s; a server that never answers must not hang
CLOSE_TIMEOUT_S = 10  # to close every server; then the closing is cancelled
GARMAN_SERVERS = {
    "contracts": "src.servers.contracts_server",
    "calculators": "src.servers.calculators_server",
}

# what mcp.Client connects to: a server in this process (tests) or a subprocess over stdio
type ServerTarget = MCPServer | StdioServerParameters
type CallTool = Callable[[dict[str, JsonValue]], Awaitable[CallToolResult]]
type Described = tuple[tuple[McpTool, ...], dict[str, str]]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class McpTool:
    """A tool of an MCP server, as the agent sees it (tools.AgentTool)."""

    server: str
    name: str
    version: str
    spec: ToolParam
    call: CallTool
    output: Validator  # of the server's outputSchema
    side_effect: bool  # False only for a tool the server marks read-only

    async def run(self, arguments: Mapping[str, JsonValue]) -> str:
        return _result_text(await self.call(dict(arguments)))

    async def check_arguments(self, arguments: Mapping[str, JsonValue]) -> None:
        """Nothing to check here: the server checks the arguments of each call it gets.

        Only a tool with a side effect is checked before a confirmation, and both garman servers
        are read-only; a server tool with a side effect would be put to the farmer unchecked.
        """

    def check_output(self, text: str) -> None:
        try:
            answer = json.loads(text)
        except json.JSONDecodeError:
            raise SchemaMismatch(f"{self.name} answered off its output schema: not JSON") from None
        # a path may mix names and indexes: sorted as text, never compared str with int
        errors = sorted(
            self.output.iter_errors(answer), key=lambda error: [str(part) for part in error.path]
        )
        if errors:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in error.path) or 'answer'}: {error.message}"
                for error in errors[:MAX_PROBLEMS]
            )
            raise SchemaMismatch(f"{self.name} answered off its output schema: {problems}")


class McpConnection:
    """Opens every server on enter and closes them all on exit; used once, tools work in between."""

    def __init__(
        self,
        servers: Mapping[str, ServerTarget],
        *,
        call_timeout_s: float,
        start_timeout_s: float = START_TIMEOUT_S,
    ) -> None:
        self._servers = dict(servers)
        self._call_timeout_s = call_timeout_s
        self._start_timeout_s = start_timeout_s
        self._used = False
        self._stack: AsyncExitStack | None = None  # the open servers; None before and after
        self.tools: tuple[McpTool, ...] = ()
        self.instructions: dict[str, str] = {}  # server name → what the server asks of a client

    async def __aenter__(self) -> Self:
        if self._used:
            raise RuntimeError("an MCP connection is opened once: make a new one")
        self._used = True
        stack = AsyncExitStack()
        start = asyncio.timeout(self._start_timeout_s)
        try:
            async with start:
                clients = {
                    name: await stack.enter_async_context(Client(target))
                    for name, target in self._servers.items()
                }
                self.tools, self.instructions = await self._describe(clients)
        except TimeoutError:
            await _close(stack)
            if not start.expired():  # a server's own timeout, not ours: keep its reason
                raise
            names = ", ".join(self._servers)
            raise TimeoutError(
                f"MCP servers {names} did not start in {self._start_timeout_s:g} s"
            ) from None
        except BaseExceptionGroup as group:  # the SDK's task groups: fail with the real reason
            await _close(stack)
            raise _cause(group) from None
        except BaseException:
            await _close(stack)
            raise
        self._stack = stack
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        stack, self._stack = self._stack, None  # a call from now on is refused (_call)
        if stack is not None:
            await _close(stack)

    async def _describe(self, clients: Mapping[str, Client]) -> Described:
        tools = [
            _agent_tool(server, tool, partial(self._call, client, tool.name))
            for server, client in clients.items()
            for tool in await _all_tools(client)
        ]
        instructions = {server: client.instructions or "" for server, client in clients.items()}
        return tuple(tools), instructions

    async def _call(
        self, client: Client, name: str, arguments: dict[str, JsonValue]
    ) -> CallToolResult:
        if self._stack is None:  # closed: the server is gone, the call would never be answered
            raise RuntimeError(f"{name}: the MCP connection is closed")
        return await client.call_tool(name, arguments, read_timeout_seconds=self._call_timeout_s)


async def _close(stack: AsyncExitStack) -> None:
    """Close every server of the stack; logged, never raised, so it hides no earlier error."""
    try:
        async with asyncio.timeout(CLOSE_TIMEOUT_S):
            await stack.aclose()
    except TimeoutError:
        logger.warning("MCP servers did not close in %g s: cancelled", CLOSE_TIMEOUT_S)
    except Exception as error:
        logger.warning("closing the MCP servers failed: %r", _cause(error), exc_info=True)


async def _all_tools(client: Client) -> list[ServerTool]:
    """Every tool of a server: the list may come in pages."""
    page = await client.list_tools()
    tools = list(page.tools)
    while page.next_cursor:
        page = await client.list_tools(cursor=page.next_cursor)
        tools.extend(page.tools)
    return tools


def _agent_tool(server: str, tool: ServerTool, call: CallTool) -> McpTool:
    """The server's tool for the agent; no version or a name the API refuses stops the start."""
    version = (tool.meta or {}).get("version")
    if not isinstance(version, str) or not VERSION_PATTERN.fullmatch(version):
        raise ValueError(f"server {server}: tool {tool.name} has no valid version in its meta")
    if not re.fullmatch(TOOL_NAME_PATTERN, tool.name):
        raise ValueError(f"server {server}: tool name {tool.name!r} is not allowed by the API")
    spec: ToolParam = {
        "name": tool.name,
        "description": tool.description or "",
        "input_schema": tool.input_schema,
    }
    read_only = tool.annotations is not None and tool.annotations.read_only_hint is True
    return McpTool(
        server=server,
        name=tool.name,
        version=version,
        spec=spec,
        call=call,
        output=_output_validator(server, tool),
        side_effect=not read_only,
    )


def _output_validator(server: str, tool: ServerTool) -> Validator:
    """A validator of the tool's outputSchema; none, or a broken one, stops the start."""
    if tool.output_schema is None:
        raise ValueError(f"server {server}: tool {tool.name} has no output schema")
    schema = tool.output_schema
    cls = validator_for(schema)
    try:
        cls.check_schema(schema)
    except SchemaError as error:
        raise ValueError(
            f"server {server}: tool {tool.name}: bad output schema: {error.message}"
        ) from None
    return cls(schema)


def _cause(error: BaseException) -> BaseException:
    """The one error inside the SDK's task groups, so the start fails with the real reason."""
    while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    return error


def _result_text(result: CallToolResult) -> str:
    """What the model reads: the structured answer as compact JSON, or the server's own text."""
    text = "\n".join(block.text for block in result.content if isinstance(block, TextContent))
    if result.is_error:
        raise ToolRefused(text or "the tool refused without a reason")
    if result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False, separators=(",", ":"))
    if not text:
        raise ValueError("the tool returned no text")
    return text


def garman_servers(
    farmer_id: str, *, extra_env: Mapping[str, str] | None = None
) -> dict[str, StdioServerParameters]:
    """Our two servers as subprocesses of this Python, for one farmer.

    The SDK gives a subprocess only a short safe list of the parent's variables (PATH, HOME, ...)
    plus these, so the API key in .env never reaches a server.
    """
    env = {FARMER_ENV: farmer_id, **(extra_env or {})}
    return {
        name: StdioServerParameters(
            command=sys.executable, args=["-m", module], env=dict(env), cwd=REPO
        )
        for name, module in GARMAN_SERVERS.items()
    }


def system_prompt(base: str, instructions: Mapping[str, str]) -> str:
    """The agent's prompt, then what each server asks of its clients, under the server's name."""
    sections = [
        f"## MCP server {server}\n{text.strip()}"
        for server, text in instructions.items()
        if text.strip()
    ]
    return "\n\n".join([base.strip(), *sections])
