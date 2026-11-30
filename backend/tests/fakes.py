"""Deterministic stand-in for Qwen so the full ReAct loop can be tested offline."""
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolLLM(BaseChatModel):
    """Calls the policy with the full message list; the policy returns the next AIMessage.
    Lets tests express "first call tool X, then answer using its result"."""
    policy: Callable[[list[BaseMessage]], AIMessage]

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Any, **kwargs: Any):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.policy(messages))])


def humans(messages):
    return [m for m in messages if isinstance(m, HumanMessage)]


def last_tool_result(messages):
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            # MCP adapters return a list of content blocks; keep only the text parts
            if isinstance(m.content, str):
                return m.content
            return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in m.content)
        if isinstance(m, HumanMessage):
            return None
    return None
