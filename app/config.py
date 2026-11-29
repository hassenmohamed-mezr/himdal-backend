"""Settings. Put your keys in a `.env` file next to this folder (copy .env.example). Real environment variables win over .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _flag(v: str | None) -> bool:
    return str(v or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM (Groq) -------------------------------------------------------------------
    groq_api_key: str = ""                                    # GROQ_API_KEY   <- put your key here (in .env)
    groq_model: str = "llama-3.3-70b-versatile"               # GROQ_MODEL     any Groq model that supports tool use
    groq_base_url: str = "https://api.groq.com/openai/v1"     # GROQ_BASE_URL
    groq_timeout_s: float = 60.0
    temperature: float = 0.1                                  # low: the model explains, it must not improvise
    max_tokens: int = 700
    max_tool_rounds: int = 4
    # --- the two tool services (each runs as its own process, see README) ---------------
    risk_url: str = "http://127.0.0.1:8001"                   # RISK_URL      clinical risk service
    mammo_url: str = "http://127.0.0.1:8002"                  # MAMMO_URL     mammography service
    tool_timeout_s: float = 180.0                             # first mammogram can be slow (model warm-up, CPU)
    mock_tools: bool = False                                  # MOCK_TOOLS=1  canned tool results (UI/dev without the models)
    # --- API ----------------------------------------------------------------------------
    history_turns: int = 8                                    # earlier turns the LLM sees
    max_message_chars: int = 4000
    max_image_mb: int = 300
    cors_origins: tuple[str, ...] = field(default_factory=lambda: ("*",))   # CORS_ORIGINS=http://localhost:8000,...
    ui_dir: str = ""                                          # UI_DIR  path of Heimdall_UI to serve at "/" (optional)

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        e = {**_load_dotenv(env_file or ROOT / ".env"), **os.environ}
        d = cls()
        origins = tuple(o.strip() for o in e.get("CORS_ORIGINS", "*").split(",") if o.strip()) or ("*",)
        return cls(
            groq_api_key=e.get("GROQ_API_KEY", "").strip(),
            groq_model=e.get("GROQ_MODEL", d.groq_model),
            groq_base_url=e.get("GROQ_BASE_URL", d.groq_base_url).rstrip("/"),
            groq_timeout_s=float(e.get("GROQ_TIMEOUT_S", d.groq_timeout_s)),
            temperature=float(e.get("GROQ_TEMPERATURE", d.temperature)),
            max_tokens=int(e.get("GROQ_MAX_TOKENS", d.max_tokens)),
            max_tool_rounds=int(e.get("MAX_TOOL_ROUNDS", d.max_tool_rounds)),
            risk_url=e.get("RISK_URL", d.risk_url).rstrip("/"),
            mammo_url=e.get("MAMMO_URL", d.mammo_url).rstrip("/"),
            tool_timeout_s=float(e.get("TOOL_TIMEOUT_S", d.tool_timeout_s)),
            mock_tools=_flag(e.get("MOCK_TOOLS")),
            history_turns=int(e.get("HISTORY_TURNS", d.history_turns)),
            max_message_chars=int(e.get("MAX_MESSAGE_CHARS", d.max_message_chars)),
            max_image_mb=int(e.get("MAX_IMAGE_MB", d.max_image_mb)),
            cors_origins=origins,
            ui_dir=e.get("UI_DIR", "").strip(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.load()
