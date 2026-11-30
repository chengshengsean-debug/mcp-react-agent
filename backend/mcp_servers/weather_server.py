"""Weather MCP server: async OpenWeather lookups, exposed as MCP tools over stdio."""
import json
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("WeatherServer")

OPENWEATHER_API_BASE = "https://api.openweathermap.org/data/2.5/weather"
USER_AGENT = "mcp-react-agent/1.0"
TIMEOUT_S = float(os.getenv("WEATHER_TIMEOUT_S", "15"))


async def fetch_weather(city: str, client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    """Call OpenWeather and return its JSON. On failure, return {"error": ...} instead of raising,
    so the agent gets a readable tool result rather than a crashed tool call."""
    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if not api_key:
        return {"error": "OPENWEATHER_API_KEY is not configured on the server"}
    params = {"q": city, "appid": api_key, "units": "metric", "lang": "zh_cn"}
    headers = {"User-Agent": USER_AGENT}
    owns_client = client is None
    client = client or httpx.AsyncClient()
    try:
        resp = await client.get(OPENWEATHER_API_BASE, params=params, headers=headers, timeout=TIMEOUT_S)
        if resp.status_code == 404:
            return {"error": f"找不到城市 '{city}'，请使用英文城市名，例如 Beijing"}
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        return {"error": "天气服务请求超时，请稍后重试"}
    except httpx.HTTPStatusError as e:
        return {"error": f"天气服务 HTTP 错误: {e.response.status_code}"}
    except Exception as e:  # network errors, bad JSON, ...
        return {"error": f"天气服务请求失败: {e}"}
    finally:
        if owns_client:
            await client.aclose()


def format_weather(data: dict[str, Any] | str) -> str:
    """Turn an OpenWeather payload into short, LLM-friendly text."""
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            return f"无法解析天气数据: {e}"
    if "error" in data:
        return f"⚠️ {data['error']}"
    main, wind = data.get("main", {}), data.get("wind", {})
    desc = (data.get("weather") or [{}])[0].get("description", "未知")
    return (
        f"🌍 {data.get('name', '未知')}, {data.get('sys', {}).get('country', '未知')}\n"
        f"🌡 温度: {main.get('temp', 'N/A')}°C（体感 {main.get('feels_like', 'N/A')}°C）\n"
        f"💧 湿度: {main.get('humidity', 'N/A')}%\n"
        f"🌬 风速: {wind.get('speed', 'N/A')} m/s\n"
        f"🌤 天气: {desc}"
    )


@mcp.tool()
async def query_weather(city: str) -> str:
    """查询指定城市的实时天气。city 必须是英文城市名，例如 Beijing、Shanghai、London。"""
    return format_weather(await fetch_weather(city.strip()))


@mcp.tool()
async def get_weather_tips(season: str) -> str:
    """获取某个季节的出行/穿衣贴士。season 取值：spring、summer、autumn、winter。"""
    tips = {
        "spring": "🌸 春季多风，注意防风保暖，预防花粉过敏。",
        "summer": "☀️ 夏季炎热，注意防暑降温，多喝水。",
        "autumn": "🍁 秋季干燥，注意补水润肺，早晚温差大。",
        "winter": "❄️ 冬季寒冷，注意防寒保暖，预防感冒。",
    }
    return tips.get(season.lower().strip(), "❓ 未知季节，请输入 spring / summer / autumn / winter。")


if __name__ == "__main__":
    mcp.run(transport="stdio")
