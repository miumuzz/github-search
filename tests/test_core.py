import json
import os
import shutil
import unittest
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from core.cache import Cache
from core.config import Config, read_web_settings, write_web_settings
from core.embeddings import EmbeddingClient, cosine
from core.github import GitHubClient
from core.llm import LLMClient, parse_json_text
from core.models import ModelListError, list_models, models_endpoint
from core.query import add_extra_keywords, build_lanes, rule_profile, sanitize_profile
from core.ranking import (
    normalize_sort_mode,
    score_repo,
    sort_modes_payload,
    sort_results,
)
from core.search import run_search
from core.similar import parse_seed, run_similar
from core.textutil import clean_readme, extract_evidence, readme_excerpt, term_in_text


@contextmanager
def temp_dir():
    # 用项目目录内自己创建的临时目录，避免沙箱/ACL 导致 SQLite 无法打开
    path = Path(__file__).resolve().parent / ("_tmp_" + uuid.uuid4().hex[:8])
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class FakeResponse:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def make_repo(full_name, description="", stars=0, license_name="MIT", pushed=None):
    owner, name = full_name.split("/", 1)
    pushed = pushed or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "id": 1,
        "full_name": full_name,
        "html_url": f"https://github.com/{full_name}",
        "description": description,
        "stars": stars,
        "forks": 1,
        "language": "Python",
        "license": license_name,
        "topics": [],
        "pushed_at": pushed,
        "updated_at": pushed,
        "archived": False,
        "fork": False,
        "default_branch": "main",
        "homepage": "",
        "size": 1,
        "matched_queries": [],
    }


class TextTests(unittest.TestCase):
    def test_term_matching(self):
        self.assertTrue(term_in_text("music player", "a music player for linux"))
        self.assertTrue(term_in_text("音乐播放器", "这是一个音乐播放器"))
        self.assertFalse(term_in_text("art", "start the engine"))
        self.assertTrue(term_in_text("github 检索", "github 检索工具"))

    def test_clean_readme(self):
        raw = "<!-- hidden --># Title\n![badge](https://x/y.svg)\n\n\nHello <b>world</b>"
        cleaned = clean_readme(raw, limit=1000)
        self.assertNotIn("hidden", cleaned)
        self.assertNotIn("badge", cleaned)
        self.assertIn("Hello", cleaned)
        self.assertIn("world", cleaned)

    def test_readme_excerpt_prefers_chinese(self):
        readme = "# Demo\n\n" + ("English intro. " * 120) + "\n\n## 中文说明\n\n这是一个音乐播放器，支持本地音乐和在线播放。\n"
        excerpt = readme_excerpt(readme, 200)
        self.assertIn("中文说明", excerpt)
        self.assertIn("音乐播放器", excerpt)
        self.assertNotIn("English intro", excerpt)
        self.assertTrue(readme_excerpt("English only README", 100).startswith("English"))

    def test_evidence_prefers_chinese(self):
        readme = "A music player for Linux.\n这是一个开源的本地音乐播放器，支持歌词和跨平台。\n"
        hits = extract_evidence(readme, [("music player", 1.0), ("音乐播放器", 1.0)])
        self.assertTrue(hits)
        self.assertIn("音乐播放器", hits[0])


class ProfileTests(unittest.TestCase):
    def test_music_query_rules(self):
        profile = rule_profile("开源免费音乐播放器")
        self.assertEqual(profile["source"], "rules")
        self.assertIn("music player", profile["github_queries"])
        self.assertIn("音乐播放器", profile["github_queries"])
        self.assertTrue(any("开源" in c for c in profile["constraints"]))

    def test_music_query_rules_with_particle(self):
        profile = rule_profile("开源免费的音乐播放器")
        self.assertIn("音乐播放器", profile["github_queries"])
        self.assertFalse(any("的音乐" in q for q in profile["github_queries"]))

    def test_github_query_rules(self):
        profile = rule_profile("GitHub上有没有人做过这种检索项目")
        self.assertIn("github search", profile["github_queries"])
        self.assertIn("github 检索", profile["github_queries"])

    def test_sanitize_profile(self):
        messy = {
            "intent": "找音乐播放器",
            "capabilities": ["播放本地音乐", "播放本地音乐", ""],
            "constraints": "开源",
            "keywords": "music player",
            "github_queries": [],
        }
        profile = sanitize_profile(messy, "开源音乐播放器", source="llm")
        self.assertEqual(profile["constraints"], ["开源"])
        self.assertEqual(profile["keywords"], ["music player"])
        self.assertEqual(profile["capabilities"], ["播放本地音乐"])
        self.assertEqual(profile["github_queries"], ["music player"])
        self.assertIsNone(sanitize_profile(["not", "a", "dict"], "x"))

    def test_extra_keywords_priority(self):
        profile = rule_profile("开源免费音乐播放器")
        profile = add_extra_keywords(profile, "audio player, music")
        self.assertEqual(profile["github_queries"][0], "audio player")
        self.assertEqual(profile["github_queries"][1], "music")

    def test_build_lanes_diverse(self):
        profile = rule_profile("开源免费音乐播放器")
        lanes = build_lanes(profile, budget=8)
        labels = [lane["label"] for lane in lanes]
        self.assertIn("music player", labels)
        self.assertIn("音乐播放器", labels)
        self.assertIn("music player in:name,description,readme", labels)
        self.assertTrue(any(lane["sort"] == "stars" for lane in lanes))
        self.assertTrue(any(lane["sort"] == "updated" for lane in lanes))
        self.assertTrue(any(lane["query"] == "topic:music-player" for lane in lanes))
        self.assertTrue(any(lane["query"] == "topic:music" for lane in lanes))
        self.assertTrue(any("in:readme" in lane["query"] for lane in lanes))
        self.assertLessEqual(len(lanes), 8)

    def test_build_lanes_budget(self):
        profile = rule_profile("GitHub 上有没有人做过这种检索项目")
        lanes = build_lanes(profile, budget=5)
        self.assertEqual(len(lanes), 5)
        self.assertTrue(any(lane["query"] == "topic:github-search" for lane in lanes))
        self.assertFalse(any(lane["query"] in ("topic:github", "topic:search") for lane in lanes))


class RankingTests(unittest.TestCase):
    def test_rule_score_prefers_match(self):
        profile = rule_profile("开源音乐播放器")
        good = make_repo("acme/music-player", "A free music player for Linux", stars=5)
        bad = make_repo("acme/database", "A database manager", stars=50000, license_name="")
        good_score = score_repo(profile, good, readme="这是一个开源音乐播放器", readme_found=True)
        bad_score = score_repo(profile, bad, readme="This is a database tool", readme_found=True)
        self.assertGreater(good_score["relevance_score"], bad_score["relevance_score"])
        self.assertTrue(good_score["evidence"])

    def test_no_license_flagged_for_open_source(self):
        profile = rule_profile("开源音乐播放器")
        repo = make_repo("acme/music-player", "music player", stars=10)
        with_license = score_repo(profile, repo)
        no_license_repo = dict(repo, license="")
        without_license = score_repo(profile, no_license_repo)
        self.assertEqual(with_license["relevance_score"], without_license["relevance_score"])
        self.assertIn("无开源许可证", without_license["flags"])
        self.assertIn("没有开源许可证", " ".join(without_license["reasons"]))

    def test_transparency_fields(self):
        profile = rule_profile("开源免费音乐播放器")
        repo = make_repo("acme/music-player", "music player", stars=10)
        repo["created_at"] = "2026-12-10T00:00:00Z"
        scored = score_repo(
            profile,
            repo,
            readme="开源免费音乐播放器，支持本地播放",
            readme_found=True,
            rrf_norm=0.5,
        )
        self.assertIn("dimensions", scored)
        self.assertIn("rrf", scored["dimensions"])
        self.assertIn("relevance", scored["dimensions"])
        self.assertIn("relevance_score", scored)
        self.assertIsNone(scored["semantic_score"])
        self.assertIn("verdict", scored)
        self.assertIn("仓库不足 30 天", scored["flags"])
        self.assertNotIn("content_score", scored)
        self.assertNotIn("score", scored)

    def test_semantic_increases_relevance(self):
        profile = rule_profile("开源音乐播放器")
        repo = make_repo("acme/music-player", "music player", stars=10)
        plain = score_repo(profile, repo, readme="music player for linux", readme_found=True)
        semantic = score_repo(
            profile,
            repo,
            readme="music player for linux",
            readme_found=True,
            semantic=100,
            semantic_weight=0.2,
        )
        self.assertGreater(semantic["relevance_score"], plain["relevance_score"])
        self.assertIn("semantic", semantic["dimensions"])

    def test_four_sorts_are_independent(self):
        results = [
            {"full_name": "a/repo-a", "relevance_score": 80, "stars": 10,
             "pushed_at": "2025-01-01T00:00:00Z", "ai": None},
            {"full_name": "b/repo-b", "relevance_score": 40, "stars": 1000,
             "pushed_at": "2026-01-01T00:00:00Z",
             "ai": {"score": 90, "verdict": "match"}},
            {"full_name": "c/repo-c", "relevance_score": 60, "stars": 500,
             "pushed_at": "2024-01-01T00:00:00Z",
             "ai": {"score": 80, "verdict": "maybe"}},
        ]

        def names(mode):
            return [item["full_name"] for item in sort_results(results, mode)]

        self.assertEqual(names("relevance"), ["a/repo-a", "c/repo-c", "b/repo-b"])
        self.assertEqual(names("stars"), ["b/repo-b", "c/repo-c", "a/repo-a"])
        self.assertEqual(names("updated"), ["b/repo-b", "a/repo-a", "c/repo-c"])
        self.assertEqual(names("ai"), ["b/repo-b", "c/repo-c", "a/repo-a"])
        self.assertEqual(
            [mode["id"] for mode in sort_modes_payload()],
            ["ai", "relevance", "stars", "updated"],
        )
        self.assertEqual(normalize_sort_mode("balanced"), "relevance")
        self.assertEqual(normalize_sort_mode("recent"), "updated")
        self.assertEqual(normalize_sort_mode("bogus"), "relevance")


class LlmTests(unittest.TestCase):
    def test_parse_json_text(self):
        self.assertEqual(parse_json_text('{"a": 1}'), {"a": 1})
        self.assertEqual(parse_json_text('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_text('说明文字 {"a": 1} 结尾'), {"a": 1})
        self.assertEqual(parse_json_text('prefix [1, 2] suffix'), [1, 2])
        with self.assertRaises(ValueError):
            parse_json_text("no json here")

    def test_endpoint_variants(self):
        def endpoint(base):
            return LLMClient(
                Config(llm_base_url=base, llm_api_key="k", llm_model="m")
            )._endpoint()

        self.assertEqual(endpoint("https://api.deepseek.com"), "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(endpoint("https://api.deepseek.com/v1"), "https://api.deepseek.com/v1/chat/completions")
        self.assertEqual(endpoint("https://openrouter.ai/api/v1"), "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(endpoint("http://localhost:11434/v1/chat/completions"), "http://localhost:11434/v1/chat/completions")


class CacheAndGitHubTests(unittest.TestCase):
    def test_cache_ttl(self):
        with temp_dir() as tmp:
            cache = Cache(Path(tmp) / "cache.db")
            cache.set_http("u", 200, "text/plain", b"hello")
            self.assertEqual(cache.get_http("u", 100)["body"], b"hello")
            self.assertIsNone(cache.get_http("u", 0))

    def test_search_normalize_and_cache(self):
        payload = {
            "total_count": 1,
            "items": [
                {
                    "id": 1,
                    "full_name": "a/b",
                    "html_url": "https://github.com/a/b",
                    "description": "music",
                    "stargazers_count": 5,
                    "forks_count": 1,
                    "language": "Python",
                    "license": {"spdx_id": "MIT", "name": "MIT License"},
                    "topics": ["music"],
                    "pushed_at": "2026-01-01T00:00:00Z",
                    "archived": False,
                    "fork": False,
                    "default_branch": "main",
                    "homepage": "",
                    "size": 1,
                }
            ],
        }
        with temp_dir() as tmp:
            cfg = Config(data_dir=Path(tmp), search_delay_anon=0, search_delay_auth=0)
            client = GitHubClient(cfg, Cache(Path(tmp) / "cache.db"))
            with mock.patch(
                "core.github.urllib.request.urlopen",
                return_value=FakeResponse(json.dumps(payload).encode()),
            ) as mocked:
                items, total = client.search_repos("music player", 5)
                self.assertEqual(items[0]["full_name"], "a/b")
                self.assertEqual(items[0]["license"], "MIT")
                self.assertEqual(total, 1)
                self.assertIn("q=music+player", mocked.call_args[0][0].full_url)
                client.search_repos("music player", 5)
                self.assertEqual(mocked.call_count, 1)
                client.search_repos("music player", 5, sort="stars")
                self.assertIn("sort=stars", mocked.call_args[0][0].full_url)
                self.assertEqual(mocked.call_count, 2)


class ModelListTests(unittest.TestCase):
    def test_models_endpoint(self):
        cases = {
            "https://api.deepseek.com": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/v1": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/v1/": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/chat/completions": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/v1/chat/completions": "https://api.deepseek.com/v1/models",
            "https://api.deepseek.com/models": "https://api.deepseek.com/models",
            "https://api.deepseek.com/v1/models": "https://api.deepseek.com/v1/models",
            "https://openrouter.ai/api/v1": "https://openrouter.ai/api/v1/models",
        }
        for base, expected in cases.items():
            self.assertEqual(models_endpoint(base), expected, base)

    def test_list_models_parses_and_dedupes(self):
        response = {
            "object": "list",
            "data": [
                {"id": "deepseek-flash", "name": "DeepSeek-V4.1-Flash", "context_window": 1048576},
                {"id": "deepseek-v4-pro", "name": "DeepSeek-V4-Pro"},
                {"id": "deepseek-flash", "name": "duplicate"},
            ],
        }
        with mock.patch(
            "core.models.urllib.request.urlopen",
            return_value=FakeResponse(json.dumps(response).encode()),
        ) as mocked:
            models = list_models("https://api.deepseek.com", "k")
            self.assertEqual([model["id"] for model in models], ["deepseek-flash", "deepseek-v4-pro"])
            self.assertEqual(models[0]["name"], "DeepSeek-V4.1-Flash")
            self.assertEqual(models[0]["context_window"], 1048576)
            self.assertIn("/v1/models", mocked.call_args[0][0].full_url)

    def test_list_models_requires_key(self):
        with self.assertRaises(ModelListError):
            list_models("https://api.deepseek.com", "")


class WebSettingsTests(unittest.TestCase):
    def test_read_write(self):
        with temp_dir() as tmp:
            write_web_settings(
                tmp,
                {
                    "llm_base_url": "https://web.example/v1",
                    "llm_api_key": "webkey",
                    "llm_model": "webmodel",
                },
            )
            data = read_web_settings(tmp)
            self.assertEqual(data["llm_base_url"], "https://web.example/v1")
            self.assertEqual(data["llm_api_key"], "webkey")
            self.assertEqual(data["llm_model"], "webmodel")
            self.assertEqual(read_web_settings(Path(tmp) / "missing"), {})

    def test_from_env_prefers_web_settings(self):
        with temp_dir() as tmp:
            write_web_settings(
                tmp,
                {
                    "llm_base_url": "https://web.example/v1",
                    "llm_api_key": "webkey",
                    "llm_model": "webmodel",
                },
            )
            env = {
                "DATA_DIR": tmp,
                "LLM_BASE_URL": "https://env.example/v1",
                "LLM_API_KEY": "envkey",
                "LLM_MODEL": "envmodel",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "core.config.load_dotenv"
            ):
                cfg = Config.from_env()
        self.assertEqual(cfg.llm_base_url, "https://web.example/v1")
        self.assertEqual(cfg.llm_api_key, "webkey")
        self.assertEqual(cfg.llm_model, "webmodel")
        self.assertTrue(cfg.llm_configured)

    def test_from_env_web_token_and_embedding(self):
        with temp_dir() as tmp:
            write_web_settings(
                tmp,
                {
                    "github_token": "web-gh-token",
                    "llm_base_url": "https://llm.example/v1",
                    "llm_api_key": "llm-key",
                    "llm_model": "llm-model",
                    "embedding_model": "embed-model",
                },
            )
            env = {
                "DATA_DIR": tmp,
                "GITHUB_TOKEN": "env-token",
                "LLM_BASE_URL": "",
                "LLM_API_KEY": "",
                "LLM_MODEL": "",
                "EMBEDDING_MODEL": "env-embed",
                "EMBEDDING_BASE_URL": "",
                "EMBEDDING_API_KEY": "",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "core.config.load_dotenv"
            ):
                cfg = Config.from_env()
        self.assertEqual(cfg.github_token, "web-gh-token")
        self.assertTrue(cfg.embedding_configured)
        self.assertEqual(cfg.embedding_model, "embed-model")
        self.assertEqual(cfg.embedding_base_url, "https://llm.example/v1")
        self.assertEqual(cfg.embedding_api_key, "llm-key")

    def test_from_env_empty_web_settings_disables(self):
        with temp_dir() as tmp:
            write_web_settings(
                tmp, {"llm_base_url": "", "llm_api_key": "", "llm_model": ""}
            )
            env = {
                "DATA_DIR": tmp,
                "LLM_BASE_URL": "https://env.example/v1",
                "LLM_API_KEY": "envkey",
                "LLM_MODEL": "envmodel",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "core.config.load_dotenv"
            ):
                cfg = Config.from_env()
        self.assertFalse(cfg.llm_configured)

    def test_rerank_token_budget(self):
        self.assertEqual(Config().llm_max_tokens_rerank, 6000)
        with temp_dir() as tmp:
            env = {"DATA_DIR": tmp, "LLM_MAX_TOKENS_RERANK": "8000"}
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "core.config.load_dotenv"
            ):
                cfg = Config.from_env()
        self.assertEqual(cfg.llm_max_tokens_rerank, 8000)


class EmbeddingTests(unittest.TestCase):
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine([1.0, 0.0], [0.0, 1.0]), 0.0)
        with self.assertRaises(ValueError):
            cosine([1.0], [1.0, 2.0])

    def test_endpoint_variants(self):
        def endpoint(base):
            return EmbeddingClient(Config(embedding_base_url=base))._endpoint()

        self.assertEqual(endpoint("https://api.openai.com"), "https://api.openai.com/v1/embeddings")
        self.assertEqual(endpoint("https://api.siliconflow.cn/v1"), "https://api.siliconflow.cn/v1/embeddings")
        self.assertEqual(endpoint("https://x.example/embeddings"), "https://x.example/embeddings")

    def test_embed_and_cache(self):
        response = {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ]
        }
        with temp_dir() as tmp:
            cfg = Config(
                embedding_base_url="https://x.example/v1",
                embedding_api_key="k",
                embedding_model="m",
                embedding_timeout=5,
            )
            cache = Cache(Path(tmp) / "cache.db")
            client = EmbeddingClient(cfg, cache)
            with mock.patch(
                "core.embeddings.urllib.request.urlopen",
                return_value=FakeResponse(json.dumps(response).encode()),
            ) as mocked:
                vectors = client.embed(["hello", "world"])
                self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
                again = client.embed(["hello", "world"])
                self.assertEqual(again, vectors)
                self.assertEqual(mocked.call_count, 1)


class FakeEmbeddingClient:
    def __init__(self, config, cache):
        pass

    def embed(self, texts):
        out = []
        for text in texts:
            lowered = text.lower()
            out.append([1.0, 0.0] if ("music" in lowered or "音乐" in text) else [0.0, 1.0])
        return out


class FakeGitHub:
    def __init__(self, config, cache, token=None):
        pass

    def search_repos(self, query, per_page=30, sort=None):
        music = make_repo("acme/music-player", "音乐播放器，开源免费", stars=10)
        music["topics"] = ["music-player", "music"]
        database = make_repo("acme/database-gui", "A database GUI tool", stars=99999, license_name="")
        return [music, database], 2

    def get_repo(self, full_name):
        if full_name == "seed/music":
            seed = make_repo("seed/music", "A free music player for Linux", stars=100)
            seed["topics"] = ["music", "music-player"]
            return seed
        raise ValueError("not found")

    def fetch_readme(self, full_name, branch="HEAD"):
        if "music" in full_name:
            return "# 音乐播放器\n这是一个开源的免费音乐播放器，支持播放本地音频。\n"
        return "# database\nA database GUI tool.\n"


class FakeLLM:
    configured = True
    rerank_calls = 0

    def __init__(self, config):
        pass

    def build_profile(self, query):
        return rule_profile(query)

    def rerank(self, query, profile, candidates):
        FakeLLM.rerank_calls += 1
        return [
            {
                "id": candidate["full_name"],
                "score": 95 if candidate["full_name"] == "acme/database-gui" else 10,
                "verdict": "match" if candidate["full_name"] == "acme/database-gui" else "reject",
                "reason": "test",
                "evidence": "",
            }
            for candidate in candidates
        ]


class PipelineTests(unittest.TestCase):
    def test_pipeline_with_fake_github(self):
        with temp_dir() as tmp:
            cfg = Config(
                data_dir=Path(tmp),
                max_queries=2,
                per_query=5,
                readme_top=5,
                search_delay_anon=0,
                search_delay_auth=0,
            )
            with mock.patch("core.search.GitHubClient", FakeGitHub):
                result = run_search("开源免费音乐播放器", cfg, use_ai=False)
        self.assertEqual(result["query"], "开源免费音乐播放器")
        self.assertEqual(result["results"][0]["full_name"], "acme/music-player")
        self.assertEqual(result["results"][0]["rank"], 1)
        self.assertNotIn("readme_text", result["results"][0])
        self.assertTrue(result["results"][0]["evidence"])
        self.assertTrue(result["stats"]["readme_fetched"] >= 1)
        self.assertTrue(any("已关闭 AI" in w for w in result["warnings"]))
        self.assertTrue(result["profile"]["github_queries"])
        self.assertEqual(result["stats"]["sort_mode"], "relevance")
        self.assertIn("sort_label", result["stats"])
        self.assertIn("relevance_score", result["results"][0])

    def test_empty_query(self):
        with self.assertRaises(ValueError):
            run_search("", Config())

    def test_ai_only_in_ai_sort(self):
        with temp_dir() as tmp:
            cfg = Config(
                data_dir=Path(tmp),
                max_queries=1,
                max_lanes=1,
                per_query=5,
                readme_top=5,
                search_delay_anon=0,
                search_delay_auth=0,
                llm_base_url="https://llm.example/v1",
                llm_api_key="k",
                llm_model="m",
            )

            def run(mode):
                FakeLLM.rerank_calls = 0
                with mock.patch("core.search.GitHubClient", FakeGitHub), mock.patch(
                    "core.search.LLMClient", FakeLLM
                ):
                    return run_search("开源免费音乐播放器", cfg, use_ai=True, sort_mode=mode)

            relevance = run("relevance")
            self.assertEqual(relevance["results"][0]["full_name"], "acme/music-player")
            self.assertFalse(relevance["stats"]["ai_used"])
            self.assertTrue(all(item.get("ai") is None for item in relevance["results"]))
            self.assertEqual(FakeLLM.rerank_calls, 0)

            stars = run("stars")
            self.assertEqual(stars["results"][0]["full_name"], "acme/database-gui")
            self.assertFalse(stars["stats"]["ai_used"])
            self.assertEqual(FakeLLM.rerank_calls, 0)

            ai = run("ai")
            self.assertEqual(ai["results"][0]["full_name"], "acme/database-gui")
            self.assertTrue(ai["stats"]["ai_used"])
            self.assertEqual(ai["results"][0]["ai"]["verdict"], "match")
            self.assertEqual(FakeLLM.rerank_calls, 1)

    def test_pipeline_with_fake_embeddings(self):
        with temp_dir() as tmp:
            cfg = Config(
                data_dir=Path(tmp),
                max_queries=2,
                readme_top=5,
                search_delay_anon=0,
                search_delay_auth=0,
                embedding_base_url="https://x.example/v1",
                embedding_api_key="k",
                embedding_model="m",
            )
            with mock.patch("core.search.GitHubClient", FakeGitHub), mock.patch(
                "core.search.EmbeddingClient", FakeEmbeddingClient
            ):
                result = run_search("开源免费音乐播放器", cfg, use_ai=True)
        self.assertTrue(result["stats"]["embedding_used"])
        top = result["results"][0]
        self.assertEqual(top["full_name"], "acme/music-player")
        self.assertIn("semantic", top["dimensions"])
        self.assertIsNotNone(top["semantic_score"])


class SimilarTests(unittest.TestCase):
    def test_parse_seed(self):
        self.assertEqual(
            parse_seed("https://github.com/navidrome/navidrome"),
            "navidrome/navidrome",
        )
        self.assertEqual(parse_seed("navidrome/navidrome/"), "navidrome/navidrome")
        self.assertEqual(parse_seed("navidrome/navidrome.git"), "navidrome/navidrome")
        with self.assertRaises(ValueError):
            parse_seed("not-a-repo")
        with self.assertRaises(ValueError):
            parse_seed("")

    def test_similar_with_fake_github(self):
        with temp_dir() as tmp:
            cfg = Config(
                data_dir=Path(tmp),
                max_queries=2,
                readme_top=5,
                search_delay_anon=0,
                search_delay_auth=0,
            )
            with mock.patch("core.similar.GitHubClient", FakeGitHub):
                result = run_similar("seed/music", cfg)
        self.assertEqual(result["mode"], "similar")
        self.assertEqual(result["seed"]["full_name"], "seed/music")
        self.assertTrue(result["results"])
        self.assertEqual(result["results"][0]["full_name"], "acme/music-player")
        self.assertIn("dimensions", result["results"][0])
        self.assertIn("topic", result["results"][0]["dimensions"])
        self.assertIn("relevance", result["results"][0]["dimensions"])
        self.assertEqual(result["stats"]["sort_mode"], "relevance")
        self.assertTrue(result["stats"]["lanes"])
        self.assertTrue(all(lane["query"] for lane in result["stats"]["lanes"]))


if __name__ == "__main__":
    unittest.main()
