"""End-to-end: FastAPI -> LangGraph ReAct loop -> real MCP servers (stdio subprocesses).
Only the LLM is replaced by a scripted fake, so this runs offline without API keys."""
import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agent import build_agent, load_tools
from app.api import create_app
from app.config import Settings, load_mcp_servers
from tests.fakes import ScriptedToolLLM, humans, last_tool_result


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_OUTPUT_DIR", str(tmp_path))
    monkeypatch.delenv("AMAP_MCP_URL", raising=False)
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    return Settings()


def test_config_resolves_paths_and_skips_unconfigured(settings):
    cfg = load_mcp_servers(settings.servers_config)
    assert set(cfg["servers"]) == {"weather", "write"}
    assert cfg["skipped"] == ["amap-maps"]          # no AMAP_MCP_URL -> skipped, not crashed
    assert cfg["servers"]["write"]["args"][0].endswith("mcp_servers/write_server.py")


def test_mcp_tools_discovered_over_stdio(settings):
    tools, _, status = asyncio.run(load_tools(settings))
    assert {t.name for t in tools} == {"query_weather", "get_weather_tips", "write_file"}
    assert status["amap-maps"].startswith("skipped")


def multi_step_policy(messages):
    """Step 1: get tips -> step 2: save them to a file -> step 3: final answer."""
    last = last_tool_result(messages)
    if last is None:
        return AIMessage(content="", tool_calls=[{"name": "get_weather_tips", "args": {"season": "winter"}, "id": "c1"}])
    if "冬季" in last:
        return AIMessage(content="", tool_calls=[{"name": "write_file",
                                                  "args": {"content": last, "title": "winter tips"}, "id": "c2"}])
    return AIMessage(content=f"完成：{last}")


def test_multi_step_tool_chain_through_api(settings, tmp_path):
    tools, _, status = asyncio.run(load_tools(settings))
    agent = build_agent(ScriptedToolLLM(policy=multi_step_policy), tools, "test prompt")
    with TestClient(create_app(settings, agent=agent, tool_status=status)) as client:
        r = client.post("/chat", json={"message": "把冬季出行贴士存成文件", "session_id": "user-aaaa-1"})
    body = r.json()
    assert r.status_code == 200, body
    assert body["tools_used"] == ["get_weather_tips", "write_file"]
    assert "已成功写入文件" in body["content"]
    saved = list(tmp_path.glob("winter_tips_*.txt"))
    assert len(saved) == 1 and "冬季" in saved[0].read_text(encoding="utf-8")


def test_sessions_are_isolated(settings):
    """The fake model reports how many user turns it can see. Each session must only see its own."""
    counter = ScriptedToolLLM(policy=lambda msgs: AIMessage(
        content=json.dumps([m.content for m in humans(msgs)], ensure_ascii=False)))
    agent = build_agent(counter, [], "test prompt")
    with TestClient(create_app(settings, agent=agent)) as client:
        post = lambda sid, msg: client.post("/chat", json={"message": msg, "session_id": sid}).json()["content"]
        post("alice-session", "我叫 Alice")
        post("bob-session-1", "我叫 Bob")
        alice = json.loads(post("alice-session", "我叫什么？"))
        bob = json.loads(post("bob-session-1", "我叫什么？"))
        assert alice == ["我叫 Alice", "我叫什么？"]
        assert bob == ["我叫 Bob", "我叫什么？"]
        # clearing one session does not affect the other
        client.delete("/sessions/alice-session")
        assert json.loads(post("alice-session", "hi")) == ["hi"]
        assert len(json.loads(post("bob-session-1", "again"))) == 3


def test_concurrent_requests_do_not_leak(settings):
    counter = ScriptedToolLLM(policy=lambda msgs: AIMessage(content=str(len(humans(msgs)))))
    agent = build_agent(counter, [], "p")
    app = create_app(settings, agent=agent)

    async def run():
        import httpx
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            reqs = [c.post("/chat", json={"message": "m", "session_id": f"user-{i % 5:04d}-x"}) for i in range(50)]
            return [r.json() for r in await asyncio.gather(*reqs)]

    out = asyncio.run(run())
    per_session = {}
    for r in out:
        per_session.setdefault(r["session_id"], []).append(int(r["content"]))
    # 10 requests per session -> each session sees exactly turns 1..10, no cross-talk
    assert all(sorted(v) == list(range(1, 11)) for v in per_session.values())


@pytest.mark.parametrize("payload,code", [
    ({"message": "hi", "session_id": "bad id!"}, 422),
    ({"message": "", "session_id": "valid-session"}, 422),
    ({"message": "hi"}, 422),
])
def test_validation(settings, payload, code):
    agent = build_agent(ScriptedToolLLM(policy=lambda m: AIMessage(content="ok")), [], "p")
    with TestClient(create_app(settings, agent=agent)) as client:
        assert client.post("/chat", json=payload).status_code == code


def test_error_mapping(settings):
    def boom(_):
        raise RuntimeError("model down")
    agent = build_agent(ScriptedToolLLM(policy=boom), [], "p")
    with TestClient(create_app(settings, agent=agent)) as client:
        r = client.post("/chat", json={"message": "hi", "session_id": "session-err"})
    assert r.status_code == 502 and "RuntimeError" in r.json()["detail"]


def test_runaway_tool_loop_is_stopped(settings):
    tools, _, _ = asyncio.run(load_tools(settings))
    looping = ScriptedToolLLM(policy=lambda m: AIMessage(content="", tool_calls=[
        {"name": "get_weather_tips", "args": {"season": "spring"}, "id": f"c{len(m)}"}]))
    agent = build_agent(looping, tools, "p")
    with TestClient(create_app(settings, agent=agent)) as client:
        r = client.post("/chat", json={"message": "loop", "session_id": "session-loop"})
    assert r.status_code == 422 and "too many tool steps" in r.json()["detail"]
