"""Terminal chat with the agent: python -m app.cli"""
import asyncio
import uuid

from langchain_core.messages import HumanMessage

from .agent import build_agent, load_tools, make_llm
from .config import Settings


async def main() -> None:
    settings = Settings()
    tools, _client, status = await load_tools(settings)
    print("MCP servers:", status)
    agent = build_agent(make_llm(settings), tools, settings.prompt_file.read_text(encoding="utf-8"))
    cfg = {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": settings.recursion_limit}
    print("\n🤖 MCP Agent ready. Type 'quit' to exit.")
    while (text := input("\n你: ").strip()).lower() != "quit":
        if not text:
            continue
        try:
            result = await agent.ainvoke({"messages": [HumanMessage(content=text)]}, cfg)
            print(f"\nAI: {result['messages'][-1].content}")
        except Exception as e:
            print(f"\n⚠️ 出错: {e}")


if __name__ == "__main__":
    asyncio.run(main())
