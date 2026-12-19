from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_SETTINGS_FIELDS = (
    "github_token",
    "llm_base_url",
    "llm_api_key",
    "llm_model",
    "embedding_base_url",
    "embedding_api_key",
    "embedding_model",
)


def web_settings_path(data_dir: Path | str) -> Path:
    return Path(data_dir) / "settings.json"


def read_web_settings(data_dir: Path | str) -> dict:
    """读取网页上保存的模型设置（data/settings.json）；损坏或不存在时返回空。"""
    path = web_settings_path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {key: value for key, value in data.items() if isinstance(value, str)}


def write_web_settings(data_dir: Path | str, data: dict) -> None:
    path = web_settings_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_web_settings(config: "Config") -> None:
    """网页设置覆盖同名 LLM 字段（.env / 环境变量作为默认值）。"""
    data = read_web_settings(config.data_dir)
    for key in WEB_SETTINGS_FIELDS:
        if key in data:
            setattr(config, key, data[key].strip())


def load_dotenv(path: Path | None = None) -> None:
    """极简 .env 加载：KEY=VALUE，不覆盖已存在的环境变量。"""
    path = path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


@dataclass
class Config:
    github_token: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: float = 60.0
    llm_max_tokens_profile: int = 1200
    # 验收要输出 20 条 JSON（reason/evidence），2000 会被截断；DeepSeek 等推理型模型还要先消耗思考 token
    llm_max_tokens_rerank: int = 6000
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_timeout: float = 60.0
    embedding_batch: int = 64
    embedding_top: int = 40
    embedding_weight: float = 0.15
    # 匿名搜索接口约 10 次/分钟，6.5s 间隔留出余量；带 token 约 30 次/分钟
    search_delay_anon: float = 6.5
    search_delay_auth: float = 2.2
    request_timeout: float = 20.0
    max_queries: int = 4
    max_lanes: int = 7
    per_query: int = 30
    readme_top: int = 20
    readme_workers: int = 8
    max_readme_chars: int = 12000
    cache_ttl_search: int = 600
    cache_ttl_readme: int = 86400
    data_dir: Path = PROJECT_ROOT / "data"

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        data_dir = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))
        web_settings = read_web_settings(data_dir)
        github_token = web_settings.get(
            "github_token", os.environ.get("GITHUB_TOKEN", "").strip()
        ).strip()
        llm_base = web_settings.get(
            "llm_base_url", os.environ.get("LLM_BASE_URL", "").strip()
        ).strip()
        llm_key = web_settings.get(
            "llm_api_key", os.environ.get("LLM_API_KEY", "").strip()
        ).strip()
        llm_model = web_settings.get(
            "llm_model", os.environ.get("LLM_MODEL", "").strip()
        ).strip()
        embedding_base = web_settings.get(
            "embedding_base_url", os.environ.get("EMBEDDING_BASE_URL", "").strip()
        ).strip()
        embedding_key = web_settings.get(
            "embedding_api_key", os.environ.get("EMBEDDING_API_KEY", "").strip()
        ).strip()
        embedding_model = web_settings.get(
            "embedding_model", os.environ.get("EMBEDDING_MODEL", "").strip()
        ).strip()
        return cls(
            github_token=github_token,
            llm_base_url=llm_base,
            llm_api_key=llm_key,
            llm_model=llm_model,
            embedding_base_url=embedding_base or llm_base,
            embedding_api_key=embedding_key or llm_key,
            embedding_model=embedding_model,
            embedding_weight=_env_float("EMBEDDING_WEIGHT", 0.15),
            embedding_top=_env_int("EMBEDDING_TOP", 40),
            llm_max_tokens_profile=_env_int("LLM_MAX_TOKENS_PROFILE", 1200),
            llm_max_tokens_rerank=_env_int("LLM_MAX_TOKENS_RERANK", 6000),
            search_delay_anon=_env_float("SEARCH_DELAY_ANON", 6.5),
            search_delay_auth=_env_float("SEARCH_DELAY_AUTH", 2.2),
            max_queries=_env_int("MAX_QUERIES", 4),
            max_lanes=_env_int("MAX_LANES", 7),
            per_query=_env_int("PER_QUERY", 30),
            readme_top=_env_int("README_TOP", 20),
            data_dir=data_dir,
        )

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_api_key and self.llm_model)

    @property
    def embedding_configured(self) -> bool:
        return bool(self.embedding_base_url and self.embedding_api_key and self.embedding_model)

    @property
    def search_delay(self) -> float:
        return self.search_delay_auth if self.github_token else self.search_delay_anon
