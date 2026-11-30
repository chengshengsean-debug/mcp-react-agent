"""File-writing MCP server: saves agent-produced notes into a sandboxed output directory."""
import os
import re
from datetime import datetime
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("WriteServer")

OUTPUT_DIR = Path(os.getenv("AGENT_OUTPUT_DIR", Path(__file__).resolve().parent.parent / "output")).resolve()
MAX_BYTES = int(os.getenv("WRITE_MAX_BYTES", str(1_000_000)))


def _safe_name(title: str | None) -> str:
    """Build a filename the model cannot use to escape OUTPUT_DIR (no '/', '..', etc.)."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    slug = re.sub(r"[^\w\-]+", "_", title or "", flags=re.UNICODE).strip("_")[:40]
    return f"{slug}_{stamp}.txt" if slug else f"note_{stamp}.txt"


def save_note(content: str, title: str | None = None) -> str:
    if not content or not content.strip():
        return "⚠️ 写入失败: 内容为空"
    if len(content.encode("utf-8")) > MAX_BYTES:
        return f"⚠️ 写入失败: 内容超过 {MAX_BYTES} 字节上限"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = (OUTPUT_DIR / _safe_name(title)).resolve()
    if OUTPUT_DIR not in path.parents:  # defence in depth
        return "⚠️ 写入失败: 非法路径"
    try:
        path.write_text(content, encoding="utf-8")
        return f"✅ 已成功写入文件: {path.name}"
    except OSError as e:
        return f"⚠️ 写入失败: {e}"


@mcp.tool()
async def write_file(content: str, title: str = "") -> str:
    """把内容保存为本地文本文件，返回文件名。content：要写入的完整内容；title：可选，用作文件名前缀。"""
    return save_note(content, title)


if __name__ == "__main__":
    mcp.run(transport="stdio")
