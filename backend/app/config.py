"""Settings and MCP server registry loading."""
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(BACKEND_DIR.parent / ".env")

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


@dataclass
class Settings:
    dashscope_api_key: str = field(default_factory=lambda: os.getenv("DASHSCOPE_API_KEY", ""))
    model: str = field(default_factory=lambda: os.getenv("MODEL", "qwen-plus"))
    servers_config: Path = field(default_factory=lambda: Path(os.getenv("MCP_SERVERS_CONFIG", BACKEND_DIR / "servers_config.json")))
    prompt_file: Path = BACKEND_DIR / "prompts" / "system_prompt.md"
    request_timeout_s: float = field(default_factory=lambda: float(os.getenv("AGENT_TIMEOUT_S", "90")))
    recursion_limit: int = field(default_factory=lambda: int(os.getenv("AGENT_RECURSION_LIMIT", "12")))
    cors_origins: list[str] = field(default_factory=lambda: os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","))


def _expand(value):
    """Recursively replace ${VAR} with environment values. Returns None if any variable is unset."""
    if isinstance(value, str):
        missing = [v for v in _ENV_PATTERN.findall(value) if not os.getenv(v)]
        if missing:
            return None
        return _ENV_PATTERN.sub(lambda m: os.environ[m.group(1)], value)
    if isinstance(value, list):
        out = [_expand(v) for v in value]
        return None if any(v is None for v in out) else out
    if isinstance(value, dict):
        out = {k: _expand(v) for k, v in value.items()}
        return None if any(v is None for v in out.values()) else out
    return value


def load_mcp_servers(path: Path) -> dict:
    """Read servers_config.json and make it runnable from any working directory:
    - "python" -> the current interpreter, script paths resolved against backend/
    - ${ENV_VARS} substituted; servers whose variables are missing are skipped (e.g. no AMap URL)
    New tools are added here only – the agent and API code do not change."""
    raw = json.loads(Path(path).read_text(encoding="utf-8")).get("mcpServers", {})
    servers, skipped = {}, []
    for name, spec in raw.items():
        spec = _expand(spec)
        if spec is None or spec.get("enabled") is False:
            skipped.append(name)
            continue
        spec.pop("enabled", None)
        if spec.get("transport") == "stdio":
            if spec.get("command") == "python":
                spec["command"] = sys.executable
            spec["args"] = [str((BACKEND_DIR / a).resolve()) if a.endswith(".py") else a for a in spec.get("args", [])]
            spec.setdefault("env", {})
            spec["env"] = {**os.environ, **spec["env"]}
        servers[name] = spec
    return {"servers": servers, "skipped": skipped}
