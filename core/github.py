from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .cache import Cache
from .config import Config


class GitHubError(RuntimeError):
    pass


class NotFoundError(GitHubError):
    pass


class RateLimitError(GitHubError):
    def __init__(self, message: str, reset_at: float | None = None):
        super().__init__(message)
        self.reset_at = reset_at


class GitHubClient:
    API_BASE = "https://api.github.com"
    RAW_BASE = "https://raw.githubusercontent.com"

    def __init__(self, config: Config, cache: Cache, token: str | None = None):
        self.config = config
        self.cache = cache
        self.token = config.github_token if token is None else token
        self.delay = config.search_delay_auth if self.token else config.search_delay_anon
        self.timeout = config.request_timeout
        self._search_lock = threading.Lock()
        self._last_search = 0.0

    def _headers(self, accept: str = "application/vnd.github+json") -> dict:
        headers = {
            "Accept": accept,
            "User-Agent": "github-search-local/0.1",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(
        self,
        url: str,
        ttl: float,
        accept: str = "application/vnd.github+json",
        is_search: bool = False,
    ) -> bytes:
        cached = self.cache.get_http(url, ttl)
        if cached is not None:
            if cached["status"] == 200:
                return cached["body"]
            if cached["status"] == 404:
                raise NotFoundError("404（缓存）")

        if is_search:
            with self._search_lock:
                wait = self.delay - (time.monotonic() - self._last_search)
                if wait > 0:
                    time.sleep(wait)
                self._last_search = time.monotonic()

        request = urllib.request.Request(url, headers=self._headers(accept))
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
                self.cache.set_http(
                    url, response.status, response.headers.get("Content-Type", ""), body
                )
                return body
        except urllib.error.HTTPError as error:
            body = b""
            try:
                body = error.read()
            except Exception:
                pass
            status = error.code
            headers = error.headers or {}
            remaining = headers.get("X-RateLimit-Remaining")
            reset_raw = headers.get("X-RateLimit-Reset")
            message = body.decode("utf-8", "replace")[:300]
            if status == 404:
                self.cache.set_http(url, 404, "text/plain", body[:200])
                raise NotFoundError(f"404: {url}") from error
            if status in (403, 429) and (remaining == "0" or "rate limit" in message.lower()):
                reset_at = None
                try:
                    reset_at = float(reset_raw) if reset_raw else None
                except ValueError:
                    pass
                raise RateLimitError(
                    f"GitHub 限流（HTTP {status}）：{message}", reset_at=reset_at
                ) from error
            raise GitHubError(f"GitHub 接口返回 HTTP {status}：{message}") from error
        except Exception as error:
            raise GitHubError(f"无法访问 GitHub：{error}") from error

    def search_repos(
        self, query: str, per_page: int = 30, sort: str | None = None
    ) -> tuple[list[dict], int]:
        params = {"q": query, "per_page": max(1, min(per_page, 50)), "page": 1}
        if sort in ("stars", "forks", "updated"):
            params["sort"] = sort
            params["order"] = "desc"
        url = f"{self.API_BASE}/search/repositories?{urllib.parse.urlencode(params)}"
        body = self._request(url, self.config.cache_ttl_search, is_search=True)
        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except ValueError as error:
            raise GitHubError("GitHub 搜索接口返回的不是 JSON") from error
        if "items" not in data:
            message = data.get("message", "unknown error")
            raise GitHubError(f"GitHub 搜索失败：{message}")
        items = [normalize_repo(item) for item in data.get("items", [])]
        return items, int(data.get("total_count", 0))

    def get_repo(self, full_name: str) -> dict:
        """按 owner/repo 取单个仓库元数据（占 core 配额，匿名 60 次/小时）。"""
        url = f"{self.API_BASE}/repos/{full_name}"
        body = self._request(url, self.config.cache_ttl_search)
        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except ValueError as error:
            raise GitHubError("GitHub 仓库接口返回的不是 JSON") from error
        if not isinstance(data, dict) or "full_name" not in data:
            raise GitHubError(f"GitHub 仓库接口返回异常：{data.get('message', 'unknown')}")
        return normalize_repo(data)

    def fetch_readme(self, full_name: str, branch: str = "HEAD") -> str:
        branch = urllib.parse.quote(branch or "HEAD", safe="/")
        names = [
            "README.md",
            "readme.md",
            "README.rst",
            "README",
            "README.txt",
            "README.zh-CN.md",
            "README_zh.md",
            "README-ZH.md",
        ]
        for name in names:
            url = f"{self.RAW_BASE}/{full_name}/{branch}/{name}"
            try:
                body = self._request(url, self.config.cache_ttl_readme, accept="text/plain")
            except NotFoundError:
                continue
            except RateLimitError:
                raise
            except GitHubError:
                continue
            text = body.decode("utf-8", "replace")
            if text.strip():
                return text
        return ""


def normalize_repo(item: dict) -> dict:
    license_info = item.get("license") or {}
    spdx = license_info.get("spdx_id") or ""
    if spdx == "NOASSERTION":
        spdx = ""
    return {
        "id": item.get("id"),
        "full_name": item.get("full_name") or "",
        "html_url": item.get("html_url") or "",
        "description": item.get("description") or "",
        "stars": int(item.get("stargazers_count") or 0),
        "forks": int(item.get("forks_count") or 0),
        "language": item.get("language") or "",
        "license": spdx or (license_info.get("name") or ""),
        "topics": item.get("topics") or [],
        "pushed_at": item.get("pushed_at") or "",
        "updated_at": item.get("updated_at") or "",
        "created_at": item.get("created_at") or "",
        "archived": bool(item.get("archived")),
        "fork": bool(item.get("fork")),
        "default_branch": item.get("default_branch") or "HEAD",
        "homepage": item.get("homepage") or "",
        "size": int(item.get("size") or 0),
    }
