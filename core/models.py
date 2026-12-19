"""列出 OpenAI 兼容服务商的可用模型（GET {base}/models）。

模型名会随服务商更新；网页设置里的「获取模型列表」用它按用户自己的 key 查询可用模型。
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from urllib.parse import urlparse


class ModelListError(RuntimeError):
    pass


def models_endpoint(base_url: str) -> str:
    """base 只给域名 / 给到 /v1 / 给到 /models / 给完整 /chat/completions 都能处理。"""
    base = (base_url or "").strip().rstrip("/")
    path = urlparse(base).path.rstrip("/")
    if path.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")]
        path = urlparse(base).path.rstrip("/")
    if path.endswith("/models"):
        return base
    if path:
        return base + "/models"
    return base + "/v1/models"


def list_models(base_url: str, api_key: str, timeout: float = 20.0) -> list[dict]:
    base = (base_url or "").strip()
    key = (api_key or "").strip()
    if not base:
        raise ModelListError("请先填写接口地址（Base URL）")
    if not key:
        raise ModelListError("请先填写 API Key")
    url = models_endpoint(base)
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "github-search-local/0.1",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = ""
        try:
            detail = error.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise ModelListError(f"获取模型列表失败（HTTP {error.code}）：{detail}") from error
    except Exception as error:
        raise ModelListError(f"获取模型列表失败：{error}") from error
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except ValueError as error:
        raise ModelListError("模型列表接口返回的不是 JSON") from error
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ModelListError("模型列表接口返回格式不符合 OpenAI 的 /models 约定")
    models: list[dict] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            ident = item.strip()
            name = ident
            context_window = None
        elif isinstance(item, dict):
            ident = str(item.get("id") or "").strip()
            name = str(item.get("name") or ident).strip()
            context_window = item.get("context_window")
        else:
            continue
        if not ident or ident in seen:
            continue
        seen.add(ident)
        entry = {"id": ident, "name": name or ident}
        if isinstance(context_window, int):
            entry["context_window"] = context_window
        models.append(entry)
    return models
