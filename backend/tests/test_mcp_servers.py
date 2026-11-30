"""Unit tests for the two MCP servers' logic (no network)."""
import httpx
import pytest

from mcp_servers import weather_server as ws
from mcp_servers import write_server as wr

SAMPLE = {"name": "Leeds", "sys": {"country": "GB"}, "main": {"temp": 7.2, "feels_like": 4.9, "humidity": 81},
          "wind": {"speed": 5.1}, "weather": [{"description": "小雨"}]}


def test_format_weather_ok():
    text = ws.format_weather(SAMPLE)
    assert "Leeds, GB" in text and "7.2°C" in text and "小雨" in text


def test_format_weather_error_and_bad_json():
    assert ws.format_weather({"error": "boom"}) == "⚠️ boom"
    assert "无法解析" in ws.format_weather("{not json")


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_fetch_weather_success(monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test")
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json=SAMPLE)

    data = await ws.fetch_weather("Leeds", client=_client(handler))
    assert data["name"] == "Leeds" and seen["q"] == "Leeds" and seen["units"] == "metric"


@pytest.mark.asyncio
@pytest.mark.parametrize("handler,expected", [
    (lambda r: httpx.Response(404), "找不到城市"),
    (lambda r: httpx.Response(500), "HTTP 错误: 500"),
    (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("t")), "超时"),
])
async def test_fetch_weather_errors_become_messages(monkeypatch, handler, expected):
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test")
    data = await ws.fetch_weather("Nowhere", client=_client(handler))
    assert expected in data["error"]


@pytest.mark.asyncio
async def test_fetch_weather_without_key(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    assert "OPENWEATHER_API_KEY" in (await ws.fetch_weather("Leeds"))["error"]


def test_write_file_sandboxed(tmp_path, monkeypatch):
    monkeypatch.setattr(wr, "OUTPUT_DIR", tmp_path.resolve())
    msg = wr.save_note("hello", title="../../etc/passwd")
    assert msg.startswith("✅")
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].read_text(encoding="utf-8") == "hello"
    assert files[0].parent == tmp_path.resolve()  # traversal attempt neutralised


def test_write_file_rejects_empty_and_huge(tmp_path, monkeypatch):
    monkeypatch.setattr(wr, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(wr, "MAX_BYTES", 10)
    assert "内容为空" in wr.save_note("   ")
    assert "上限" in wr.save_note("x" * 11)
