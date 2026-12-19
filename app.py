from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from core.cache import Cache
from core.config import Config, read_web_settings, write_web_settings
from core.github import GitHubError, NotFoundError
from core.models import ModelListError, list_models
from core.ranking import sort_modes_payload
from core.search import run_search
from core.similar import run_similar

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
MAX_BODY = 64 * 1024


def status_payload(config: Config) -> dict:
    """返回给前端的配置状态；绝不返回 API Key 原文。"""
    return {
        "llm_configured": config.llm_configured,
        "llm_base_url": config.llm_base_url,
        "llm_model": config.llm_model,
        "llm_api_key_set": bool(config.llm_api_key),
        "embedding_configured": config.embedding_configured,
        "embedding_base_url": config.embedding_base_url,
        "embedding_model": config.embedding_model,
        "embedding_api_key_set": bool(config.embedding_api_key),
        "github_token": bool(config.github_token),
        "model": config.llm_model if config.llm_configured else "",
        "search_delay_seconds": config.search_delay,
        "max_queries": config.max_queries,
        "sort_modes": sort_modes_payload(),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "github-search/0.1"
    config: Config

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, name: str, content_type: str) -> None:
        path = WEB_ROOT / name
        try:
            data = path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._file("index.html", "text/html; charset=utf-8")
        elif path == "/app.js":
            self._file("app.js", "application/javascript; charset=utf-8")
        elif path == "/style.css":
            self._file("style.css", "text/css; charset=utf-8")
        elif path == "/api/status":
            self._json(200, status_payload(self.config))
        elif path == "/api/history":
            cache = Cache(self.config.data_dir / "cache.db")
            self._json(200, {"history": cache.recent_searches(10)})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in ("/api/search", "/api/similar", "/api/settings", "/api/models"):
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_BODY:
            self._json(400, {"error": "请求体过大或为空"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "请求不是合法 JSON"})
            return

        if path == "/api/settings":
            self._save_settings(body)
            return

        if path == "/api/models":
            base_url = str(body.get("llm_base_url") or "").strip() or self.config.llm_base_url
            api_key = str(body.get("llm_api_key") or "").strip() or self.config.llm_api_key
            if not base_url:
                self._json(400, {"error": "请先填写接口地址（Base URL）"})
                return
            if not api_key:
                self._json(400, {"error": "请先填写 API Key"})
                return
            parsed = urlparse(base_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                self._json(400, {"error": "接口地址需要以 http:// 或 https:// 开头"})
                return
            try:
                models = list_models(base_url, api_key, timeout=30.0)
            except ModelListError as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, {"ok": True, "models": models})
            return

        if path == "/api/similar":
            repo = str(body.get("repo") or "").strip()
            if not repo:
                self._json(400, {"error": "请填写 owner/repo 或 GitHub 仓库 URL"})
                return
            if len(repo) > 300:
                self._json(400, {"error": "仓库名太长"})
                return
            sort_mode = str(body.get("sort") or "relevance").strip()
            try:
                result = run_similar(repo, self.config, sort_mode=sort_mode)
            except ValueError as exc:
                self._json(400, {"error": str(exc)})
                return
            except NotFoundError as exc:
                self._json(404, {"error": f"找不到仓库：{exc}"})
                return
            except GitHubError as exc:
                self._json(502, {"error": f"访问 GitHub 失败：{exc}"})
                return
            except Exception as exc:
                self._json(500, {"error": f"相似检索失败：{exc}"})
                return
            self._json(200, result)
            return

        query = str(body.get("query") or "").strip()
        if not query:
            self._json(400, {"error": "查询不能为空"})
            return
        if len(query) > 500:
            self._json(400, {"error": "查询太长（最多 500 字）"})
            return
        use_ai = bool(body.get("use_ai", True))
        extra_keywords = str(body.get("extra_keywords") or "")
        sort_mode = str(body.get("sort") or "relevance").strip()
        try:
            result = run_search(
                query,
                self.config,
                use_ai=use_ai,
                extra_keywords=extra_keywords,
                sort_mode=sort_mode,
            )
        except Exception as exc:
            self._json(500, {"error": f"检索失败：{exc}"})
            return
        self._json(200, result)

    def _save_settings(self, body: dict) -> None:
        data_dir = self.config.data_dir
        old_settings = read_web_settings(data_dir)
        new_settings = dict(old_settings)
        try:
            clear_llm = bool(body.get("clear_llm"))
            clear_embedding = bool(body.get("clear_embedding"))
            clear_github_token = bool(body.get("clear_github_token"))
            has_llm_body = any(k in body for k in ("llm_base_url", "llm_api_key", "llm_model"))
            configure_llm = bool(body.get("configure_llm", has_llm_body and not clear_llm))
            has_embedding_body = any(
                k in body for k in ("embedding_base_url", "embedding_api_key", "embedding_model")
            )
            configure_embedding = bool(
                body.get("configure_embedding", has_embedding_body and not clear_embedding)
            )
            configure_token = bool(
                body.get(
                    "configure_github_token",
                    bool(str(body.get("github_token") or "").strip()) and not clear_github_token,
                )
            )

            if clear_llm:
                for key in ("llm_base_url", "llm_api_key", "llm_model"):
                    new_settings[key] = ""
                configure_llm = False
            if clear_embedding:
                for key in ("embedding_base_url", "embedding_api_key", "embedding_model"):
                    new_settings[key] = ""
                configure_embedding = False
            if clear_github_token:
                new_settings["github_token"] = ""
                configure_token = False

            if configure_llm:
                base_url = str(body.get("llm_base_url") or "").strip()
                model = str(body.get("llm_model") or "").strip()
                api_key = str(body.get("llm_api_key") or "").strip()
                if not base_url:
                    self._json(400, {"error": "请填写模型接口地址（Base URL）"})
                    return
                if not model:
                    self._json(400, {"error": "请填写模型名称"})
                    return
                if len(base_url) > 500 or len(model) > 200 or len(api_key) > 500:
                    self._json(400, {"error": "配置内容太长"})
                    return
                parsed = urlparse(base_url)
                if parsed.scheme not in ("http", "https") or not parsed.netloc:
                    self._json(400, {"error": "接口地址需要以 http:// 或 https:// 开头"})
                    return
                if not (api_key or self.config.llm_api_key):
                    self._json(400, {"error": "请填写 API Key"})
                    return
                new_settings["llm_base_url"] = base_url
                new_settings["llm_model"] = model
                if api_key:
                    new_settings["llm_api_key"] = api_key

            if configure_embedding:
                emb_base = str(body.get("embedding_base_url") or "").strip()
                emb_key = str(body.get("embedding_api_key") or "").strip()
                emb_model = str(body.get("embedding_model") or "").strip()
                if not emb_model:
                    self._json(400, {"error": "请填写语义模型名称（Embedding Model）"})
                    return
                if len(emb_base) > 500 or len(emb_key) > 500 or len(emb_model) > 200:
                    self._json(400, {"error": "配置内容太长"})
                    return
                if emb_base:
                    parsed = urlparse(emb_base)
                    if parsed.scheme not in ("http", "https") or not parsed.netloc:
                        self._json(400, {"error": "语义接口地址需要以 http:// 或 https:// 开头"})
                        return
                new_settings["embedding_base_url"] = emb_base
                new_settings["embedding_model"] = emb_model
                if emb_key:
                    new_settings["embedding_api_key"] = emb_key

            if configure_token:
                token = str(body.get("github_token") or "").strip()
                if not token:
                    self._json(400, {"error": "请填写 GitHub Token"})
                    return
                if len(token) > 500:
                    self._json(400, {"error": "Token 太长"})
                    return
                new_settings["github_token"] = token

            if not (
                clear_llm
                or clear_embedding
                or clear_github_token
                or configure_llm
                or configure_embedding
                or configure_token
            ):
                self._json(400, {"error": "没有修改任何设置"})
                return

            write_web_settings(data_dir, new_settings)
            new_config = Config.from_env()
            errors: list[str] = []
            if configure_llm and not new_config.llm_configured:
                errors.append("聊天模型配置不完整")
            if configure_embedding and not new_config.embedding_configured:
                errors.append(
                    "语义检索配置不完整：需要模型名，以及可用的 Base URL/API Key（可复用聊天模型配置）"
                )
            if errors:
                write_web_settings(data_dir, old_settings)
                self._json(400, {"error": "；".join(errors)})
                return
            type(self).config = new_config
            self._json(
                200,
                {
                    "ok": True,
                    "message": "设置已保存。",
                    "status": status_payload(new_config),
                },
            )
        except OSError as exc:
            self._json(500, {"error": f"无法保存设置：{exc}"})


def _port_in_use(host: str, port: int) -> bool:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.25)
        return sock.connect_ex((probe_host, port)) == 0


def main() -> None:
    parser = argparse.ArgumentParser(description="GitHub 精准检索（本地 Web UI）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="启动后自动打开浏览器（start.bat 使用）")
    args = parser.parse_args()

    config = Config.from_env()
    Handler.config = config

    server = None
    last_error: OSError | None = None
    for candidate in range(args.port, args.port + 20):
        if _port_in_use(args.host, candidate):
            continue
        try:
            server = ThreadingHTTPServer((args.host, candidate), Handler)
        except OSError as exc:
            last_error = exc
            continue
        break
    if server is None:
        print(f"启动失败：{args.host}:{args.port} 起 20 个端口都被占用。", file=sys.stderr)
        if last_error:
            print(f"最后一个错误：{last_error}", file=sys.stderr)
        raise SystemExit(1)

    selected_port = server.server_address[1]
    url_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{url_host}:{selected_port}"
    if selected_port != args.port:
        print(f"端口 {args.port} 已被占用，自动改用 {selected_port}。")
    print(f"github_search 已启动：{url}")
    print(f"  LLM: {'已配置 ' + config.llm_model if config.llm_configured else '未配置（规则模式）'}")
    print(f"  语义检索: {'已配置 ' + config.embedding_model if config.embedding_configured else '未配置（只用关键词）'}")
    print(f"  GitHub Token: {'已配置' if config.github_token else '未配置（匿名限流）'}")
    print("  按 Ctrl+C 停止服务；关闭本窗口也会停止。")
    if args.open:
        timer = threading.Timer(0.8, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
