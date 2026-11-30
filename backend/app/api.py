"""FastAPI chat service with per-session conversation isolation."""
import asyncio
import logging
import re
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from .agent import build_agent, load_tools, make_llm
from .config import Settings

log = logging.getLogger(__name__)
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(description="Client-generated id (e.g. UUID). One per user/conversation.")


class ChatResponse(BaseModel):
    content: str
    session_id: str
    tools_used: list[str] = []
    latency_ms: int


def create_app(settings: Settings | None = None, agent=None, tool_status: dict | None = None) -> FastAPI:
    """`agent` can be injected (tests); otherwise it is built from MCP servers at startup."""
    settings = settings or Settings()
    state = {"agent": agent, "tool_status": tool_status or {}}
    # One lock per session: two requests from the same session run in order, so they cannot
    # interleave writes to the same conversation state. Different sessions run concurrently.
    locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["agent"] is None:
            tools, _client, status = await load_tools(settings)
            log.info("Loaded %d MCP tools: %s", len(tools), [t.name for t in tools])
            prompt = settings.prompt_file.read_text(encoding="utf-8")
            state["agent"] = build_agent(make_llm(settings), tools, prompt)
            state["tool_status"] = status
        yield

    app = FastAPI(title="MCP ReAct Agent API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])

    @app.get("/health")
    async def health():
        return {"status": "ok" if state["agent"] else "starting", "mcp_servers": state["tool_status"]}

    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        if state["agent"] is None:
            raise HTTPException(503, "Agent is not ready yet")
        if not SESSION_ID.match(req.session_id):
            raise HTTPException(422, "session_id must be 8-64 chars of letters, digits, '-' or '_'")
        # thread_id = session_id: the checkpointer keys all history by it, so users never see
        # each other's context (the original version used one shared thread_id for everyone).
        cfg = {"configurable": {"thread_id": req.session_id}, "recursion_limit": settings.recursion_limit}
        t0 = time.perf_counter()
        async with locks[req.session_id]:
            try:
                before = len((await state["agent"].aget_state(cfg)).values.get("messages", []))
                result = await asyncio.wait_for(
                    state["agent"].ainvoke({"messages": [HumanMessage(content=req.message)]}, cfg),
                    timeout=settings.request_timeout_s)
            except asyncio.TimeoutError:
                raise HTTPException(504, "The agent took too long to answer. Please try again.")
            except GraphRecursionError:
                raise HTTPException(422, "The task needed too many tool steps. Please split it into smaller requests.")
            except Exception as e:
                log.exception("Agent error (session %s)", req.session_id)
                raise HTTPException(502, f"Upstream model/tool error: {type(e).__name__}")
        new_msgs = result["messages"][before:]
        final = str(result["messages"][-1].content)
        if final.startswith("Sorry, need more steps"):  # create_react_agent's built-in step-budget stop
            raise HTTPException(422, "The task needed too many tool steps. Please split it into smaller requests.")
        tools_used = [c["name"] for m in new_msgs if isinstance(m, AIMessage) for c in (m.tool_calls or [])]
        return ChatResponse(content=final, session_id=req.session_id,
                            tools_used=tools_used, latency_ms=int((time.perf_counter() - t0) * 1000))

    @app.post("/sessions")
    async def new_session():
        return {"session_id": uuid.uuid4().hex}

    @app.delete("/sessions/{session_id}")
    async def clear_session(session_id: str):
        if not SESSION_ID.match(session_id):
            raise HTTPException(422, "invalid session_id")
        saver = state["agent"].checkpointer
        if hasattr(saver, "adelete_thread"):
            await saver.adelete_thread(session_id)
        locks.pop(session_id, None)
        return {"cleared": session_id}

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()  # run with: uvicorn app.api:app --port 8000
