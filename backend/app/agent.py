"""Builds the LangGraph ReAct agent from whatever tools the MCP servers expose."""
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from .config import Settings, load_mcp_servers

log = logging.getLogger(__name__)


def make_llm(settings: Settings) -> BaseChatModel:
    from langchain_community.chat_models import ChatTongyi

    if not settings.dashscope_api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set – copy .env.example to .env and fill it in")
    # streaming=False is deliberate: during development, streamed tool-call chunks from ChatTongyi
    # intermittently raised index errors inside LangGraph when it merged them in multi-step ReAct
    # runs. The HTTP API returns whole replies anyway, so turning streaming off costs nothing and
    # makes tool calling reliable.
    return ChatTongyi(model=settings.model, api_key=settings.dashscope_api_key, streaming=False)


async def load_tools(settings: Settings) -> tuple[list[BaseTool], MultiServerMCPClient, dict]:
    cfg = load_mcp_servers(settings.servers_config)
    if cfg["skipped"]:
        log.info("Skipping MCP servers with missing config: %s", cfg["skipped"])
    client = MultiServerMCPClient(cfg["servers"])
    tools: list[BaseTool] = []
    status = {}
    # Load server by server so one broken server (e.g. remote AMap down) does not take the agent down.
    for name in cfg["servers"]:
        try:
            server_tools = await client.get_tools(server_name=name)
            tools.extend(server_tools)
            status[name] = [t.name for t in server_tools]
        except Exception as e:
            log.error("MCP server '%s' failed to load: %s", name, e)
            status[name] = f"error: {e}"
    for name in cfg["skipped"]:
        status[name] = "skipped (not configured)"
    return tools, client, status


def build_agent(llm: BaseChatModel, tools: list[BaseTool], prompt: str,
                checkpointer: BaseCheckpointSaver | None = None):
    """ReAct loop: LLM decides -> ToolNode runs MCP tool -> result fed back, until a final answer.
    The checkpointer stores each conversation under its own thread_id (session isolation)."""
    return create_react_agent(model=llm, tools=tools, prompt=prompt,
                              checkpointer=checkpointer or InMemorySaver())
