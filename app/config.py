"""Settings. Put your keys in a `.env` file next to this folder (copy .env.example). The .env file WINS over leftover shell variables (a stale GROQ_API_KEY in the terminal used to override it silently)."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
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
            v = v.strip()
            if v[:1] not in ('"', "'"):
                v = "" if v.startswith("#") else re.sub(r"\s+#.*$", "", v)                  # trailing "  # comment" is not part of the value
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _flag(v: str | None) -> bool:
    return str(v or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM (Groq) -------------------------------------------------------------------
    groq_api_key: str = ""                                    # GROQ_API_KEY   <- put your key here (in .env)
    groq_model: str = "openai/gpt-oss-120b"                   # GROQ_MODEL     any Groq model with tool use available to YOUR account
    groq_base_url: str = "https://api.groq.com/openai/v1"     # GROQ_BASE_URL
    groq_timeout_s: float = 60.0
    temperature: float = 0.1                                  # low: the model explains, it must not improvise
    max_tokens: int = 800                                     # gpt-oss spends part of this budget on reasoning tokens
    reasoning_effort: str = "low"                             # GROQ_REASONING_EFFORT  low|medium|high (only sent to openai/gpt-oss-* models)
    key_source: str = ""                                      # where GROQ_API_KEY came from (".env" / "environment"), for /api/health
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
    # The launcher serves the UI from this backend (same address, no CORS needed). These origins only allow the UI's
    # stand-alone dev server; CORS_ORIGINS=* opens it to any web page, which can then send patient data here.
    cors_origins: tuple[str, ...] = ("http://localhost:8080", "http://127.0.0.1:8080")
    keys_file: str = ""                                       # HIMDAL_KEYS_FILE  where screen-added Groq keys are saved
    settings_from_network: bool = False                       # SETTINGS_FROM_NETWORK=1  allow the key screen from other computers
    ui_dir: str = ""                                          # UI_DIR  path of Heimdall_UI to serve at "/" (optional)
    auth_user: str = ""                                       # HIMDAL_AUTH_USER  one login for the whole site (with the hash)
    auth_hash: str = ""                                       # HIMDAL_AUTH_HASH  bcrypt hash of its password

    def keys_path(self) -> Path:
        return Path(self.keys_file) if self.keys_file else ROOT / "data" / "groq_keys.json"

    def patients_path(self) -> Path:
        return self.keys_path().parent / "patients.json"

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        if env_file is None and os.environ.get("HIMDAL_ENV_FILE", "").strip():   # umbrella repo: one shared .env
            env_file = Path(os.environ["HIMDAL_ENV_FILE"])
        file_env = _load_dotenv(env_file or ROOT / ".env")
        e = {**os.environ, **file_env}                         # .env wins
        d = cls()
        key = e.get("GROQ_API_KEY", "").strip()
        source = ".env" if file_env.get("GROQ_API_KEY", "").strip() else ("environment" if key else "")
        if source == ".env" and os.environ.get("GROQ_API_KEY", "").strip() not in ("", key):
            print("NOTE: a different GROQ_API_KEY is set in the shell environment; the one in .env is used.")
        raw_origins = e.get("CORS_ORIGINS")
        origins = d.cors_origins if raw_origins is None or not raw_origins.strip() else tuple(o.strip() for o in raw_origins.split(",") if o.strip())
        return cls(
            groq_api_key=key,
            key_source=source,
            groq_model=e.get("GROQ_MODEL", d.groq_model),
            groq_base_url=e.get("GROQ_BASE_URL", d.groq_base_url).rstrip("/"),
            groq_timeout_s=float(e.get("GROQ_TIMEOUT_S", d.groq_timeout_s)),
            temperature=float(e.get("GROQ_TEMPERATURE", d.temperature)),
            max_tokens=int(e.get("GROQ_MAX_TOKENS", d.max_tokens)),
            reasoning_effort=e.get("GROQ_REASONING_EFFORT", d.reasoning_effort).strip().lower(),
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
            keys_file=e.get("HIMDAL_KEYS_FILE", "").strip(),
            settings_from_network=_flag(e.get("SETTINGS_FROM_NETWORK")),
            auth_user=e.get("HIMDAL_AUTH_USER", "").strip(),
            auth_hash=e.get("HIMDAL_AUTH_HASH", "").strip(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.load()
