from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .cache import Cache
from .config import Config
from .embeddings import EmbeddingClient, cosine
from .github import GitHubClient, GitHubError, RateLimitError
from .llm import LLMClient
from .query import add_extra_keywords, build_lanes, build_profile
from .ranking import (
    normalize_sort_mode,
    score_repo,
    sort_key_for_repo,
    sort_label,
    sort_results,
)
from .textutil import clean_readme, readme_excerpt


def _repo_text(repo: dict, readme: str = "") -> str:
    parts = [
        repo.get("full_name", ""),
        repo.get("description") or "",
        " ".join(repo.get("topics") or []),
    ]
    if readme:
        parts.append(readme[:6000])
    return "\n".join(part for part in parts if part)[:8000]


def _rrf_normalize(candidates: dict[str, dict], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion：多路命中的仓库得分更高；归一化到 0..1。"""
    raw: dict[str, float] = {}
    for name, repo in candidates.items():
        raw[name] = sum(1.0 / (k + lane["rank"]) for lane in repo.get("lanes", []))
    max_raw = max(raw.values(), default=0.0)
    if max_raw <= 0:
        return {}
    return {name: value / max_raw for name, value in raw.items()}


def _lane_stats(lanes: list[dict]) -> list[dict]:
    return [
        {"label": lane["label"], "query": lane["query"], "sort": lane.get("sort")}
        for lane in lanes
    ]


def run_search(
    query: str,
    config: Config | None = None,
    use_ai: bool = True,
    extra_keywords: str = "",
    sort_mode: str = "relevance",
) -> dict:
    config = config or Config.from_env()
    requested_sort = normalize_sort_mode(sort_mode)
    started = time.time()
    query = (query or "").strip()
    if not query:
        raise ValueError("查询不能为空")

    warnings: list[str] = []
    cache = Cache(config.data_dir / "cache.db")

    llm = LLMClient(config) if (use_ai and config.llm_configured) else None
    embedder = EmbeddingClient(config, cache) if (use_ai and config.embedding_configured) else None
    if use_ai and not config.llm_configured:
        warnings.append("未配置模型：只使用规则查询与规则排序，召回质量有限。")
    if not use_ai:
        warnings.append("已关闭 AI：只使用规则查询与规则排序。")

    effective_sort = requested_sort
    if requested_sort == "ai" and llm is None:
        effective_sort = "relevance"
        if use_ai:
            warnings.append("AI 推荐需要可用的聊天模型（当前未配置）；已按相关度排序。")
        else:
            warnings.append("AI 推荐需要启用「用 AI」并配置聊天模型；已按相关度排序。")
    pre_mode = "relevance" if effective_sort == "ai" else effective_sort

    profile, profile_warnings = build_profile(query, llm)
    warnings.extend(profile_warnings)
    profile = add_extra_keywords(profile, extra_keywords)

    gh = GitHubClient(config, cache)
    # 匿名搜索限流 10 次/分钟：默认把路数压到 6，避免一轮就打光配额
    lane_budget = config.max_lanes if config.github_token else min(config.max_lanes, 6)
    lanes = build_lanes(profile, budget=max(1, lane_budget))
    if not lanes:
        lanes = [{"label": query, "query": query, "sort": None}]

    candidates: dict[str, dict] = {}
    searches_run = 0
    for lane in lanes:
        label = lane["label"]
        lane_query = lane["query"]
        lane_sort = lane.get("sort")
        try:
            items, _total = gh.search_repos(
                lane_query, per_page=config.per_query, sort=lane_sort
            )
            searches_run += 1
        except RateLimitError as exc:
            warnings.append(f"GitHub 搜索限流，已停止继续搜索：{exc}")
            break
        except GitHubError as exc:
            warnings.append(f"搜索「{label}」失败：{exc}")
            continue
        for rank, item in enumerate(items, start=1):
            if not item.get("full_name") or item.get("fork"):
                continue
            name = item["full_name"]
            existing = candidates.get(name)
            if existing is None:
                item = dict(item)
                item["matched_queries"] = []
                item["lanes"] = []
                candidates[name] = item
                existing = item
            if label not in existing["matched_queries"]:
                existing["matched_queries"].append(label)
            existing["lanes"].append(
                {
                    "label": label,
                    "query": lane_query,
                    "sort": lane_sort,
                    "rank": rank,
                }
            )

    rrf = _rrf_normalize(candidates)
    for name, repo in candidates.items():
        repo["rrf_norm"] = rrf.get(name, 0.0)

    if not candidates:
        warnings.append(
            "没有拿到候选仓库。检查网络/代理后重试（匿名搜索限流约 10 次/分钟）。"
        )
        result = {
            "query": query,
            "profile": profile,
            "results": [],
            "warnings": warnings,
            "stats": {
                "queries": [lane["label"] for lane in lanes],
                "lanes": _lane_stats(lanes),
                "queries_run": searches_run,
                "candidates": 0,
                "readme_fetched": 0,
                "ai_used": False,
                "embedding_used": False,
                "sort_mode": effective_sort,
                "sort_label": sort_label(effective_sort),
                "sort_requested": requested_sort,
                "elapsed_ms": int((time.time() - started) * 1000),
            },
        }
        try:
            cache.log_search(query, profile, result)
        except Exception:
            pass
        return result

    # 预排序：按所选排序的主指标决定给哪些仓库抓 README（AI 推荐用相关度预筛）
    pre: list[tuple[dict, dict]] = []
    for repo in candidates.values():
        scored = score_repo(
            profile,
            repo,
            readme="",
            readme_found=False,
            rrf_norm=repo.get("rrf_norm", 0.0),
            semantic=repo.get("semantic"),
            semantic_weight=config.embedding_weight,
        )
        pre.append((repo, scored))
    pre.sort(key=lambda pair: sort_key_for_repo(pair[0], pair[1]["relevance_score"], pre_mode))
    semantic_used = False
    if embedder is not None and pre:
        pool_n = min(len(pre), max(config.readme_top, config.embedding_top))
        pool = pre[:pool_n]
        try:
            vectors = embedder.embed([query] + [_repo_text(repo) for repo, _ in pool])
            query_vector = vectors[0]
            adjusted: list[tuple[dict, dict]] = []
            for (repo, _), vector in zip(pool, vectors[1:]):
                semantic = max(0.0, min(1.0, cosine(query_vector, vector))) * 100.0
                repo["semantic"] = round(semantic, 1)
                scored = score_repo(
                    profile,
                    repo,
                    readme="",
                    readme_found=False,
                    rrf_norm=repo.get("rrf_norm", 0.0),
                    semantic=repo["semantic"],
                    semantic_weight=config.embedding_weight,
                )
                adjusted.append((repo, scored))
            pre = sorted(
                adjusted + pre[pool_n:],
                key=lambda pair: sort_key_for_repo(pair[0], pair[1]["relevance_score"], pre_mode),
            )
            semantic_used = True
        except Exception as exc:
            warnings.append(f"语义召回失败（继续用关键词）：{exc}")
    top_repos = [repo for repo, _ in pre[: config.readme_top]]

    # 并发抓 README（raw.githubusercontent.com 不占 API 配额）
    readme_map: dict[str, str] = {}

    def fetch(repo: dict):
        try:
            text = gh.fetch_readme(repo["full_name"], repo.get("default_branch") or "HEAD")
        except Exception:
            return repo["full_name"], ""
        return repo["full_name"], text or ""

    with ThreadPoolExecutor(max_workers=max(1, config.readme_workers)) as pool:
        futures = [pool.submit(fetch, repo) for repo in top_repos]
        for future in as_completed(futures):
            try:
                name, text = future.result()
            except Exception:
                continue
            readme_map[name] = text

    cleaned_map = {
        repo["full_name"]: clean_readme(
            readme_map.get(repo["full_name"], ""), limit=config.max_readme_chars
        )
        for repo in top_repos
    }
    if embedder is not None and top_repos:
        try:
            vectors = embedder.embed(
                [query]
                + [_repo_text(repo, cleaned_map.get(repo["full_name"], "")) for repo in top_repos]
            )
            query_vector = vectors[0]
            for repo, vector in zip(top_repos, vectors[1:]):
                repo["semantic"] = round(
                    max(0.0, min(1.0, cosine(query_vector, vector))) * 100.0, 1
                )
            semantic_used = True
        except Exception as exc:
            warnings.append(f"语义精排失败（继续用关键词）：{exc}")

    full_results: list[dict] = []
    for repo in top_repos:
        readme = cleaned_map.get(repo["full_name"], "")
        scored = score_repo(
            profile,
            repo,
            readme=readme,
            readme_found=bool(readme),
            rrf_norm=repo.get("rrf_norm", 0.0),
            semantic=repo.get("semantic"),
            semantic_weight=config.embedding_weight,
        )
        reasons = list(scored["reasons"])
        if len(repo["lanes"]) > 1:
            reasons.insert(0, f"多路命中 {len(repo['lanes'])} 条路径：" + "、".join(repo["matched_queries"][:4]))
        full_results.append(
            {
                "full_name": repo["full_name"],
                "html_url": repo["html_url"],
                "description": repo["description"],
                "stars": repo["stars"],
                "forks": repo["forks"],
                "language": repo["language"],
                "license": repo["license"],
                "topics": repo["topics"],
                "pushed_at": repo["pushed_at"],
                "created_at": repo.get("created_at", ""),
                "archived": repo["archived"],
                "homepage": repo["homepage"],
                "matched_queries": repo["matched_queries"],
                "lanes": repo["lanes"],
                "rrf_norm": repo.get("rrf_norm", 0.0),
                "semantic_score": scored["semantic_score"],
                "relevance_score": scored["relevance_score"],
                "dimensions": scored["dimensions"],
                "flags": scored["flags"],
                "verdict": scored["verdict"],
                "reasons": reasons,
                "evidence": scored["evidence"],
                "readme_found": bool(readme),
                "readme_excerpt": readme_excerpt(readme, 1500),
                "readme_text": readme,
                "ai": None,
            }
        )
    full_results.sort(
        key=lambda item: sort_key_for_repo(item, item["relevance_score"], pre_mode)
    )

    # AI 验收只在「AI 推荐」排序里运行；其它排序不受 AI 影响
    ai_used = False
    if effective_sort == "ai" and llm is not None and full_results:
        finalists = full_results[:20]
        try:
            items = llm.rerank(query, profile, finalists)
            by_id = {
                str(item.get("id")): item
                for item in items
                if isinstance(item, dict) and item.get("id")
            }
            for result in finalists:
                ai_item = by_id.get(result["full_name"])
                if not ai_item:
                    continue
                try:
                    ai_score = float(ai_item.get("score", 0))
                except (TypeError, ValueError):
                    ai_score = 0.0
                ai_score = max(0.0, min(100.0, ai_score))
                verdict = str(ai_item.get("verdict") or "maybe").lower()
                if verdict not in ("match", "maybe", "reject"):
                    verdict = "maybe"
                reason = str(ai_item.get("reason") or "").strip()[:400]
                evidence = str(ai_item.get("evidence") or "").strip()[:300]
                evidence_verified = False
                if evidence:
                    haystack = (
                        (result.get("description") or "") + "\n" + (result.get("readme_text") or "")
                    ).lower()
                    evidence_verified = evidence.lower()[:80] in haystack
                result["ai"] = {
                    "score": round(ai_score, 1),
                    "verdict": verdict,
                    "reason": reason,
                    "evidence": evidence,
                    "evidence_verified": evidence_verified,
                }
            evaluated_count = sum(1 for result in finalists if result.get("ai"))
            if evaluated_count == 0:
                ai_used = False
                effective_sort = "relevance"
                warnings.append("模型验收没有返回有效结果，已按相关度排序。")
            else:
                ai_used = True
                missing_count = len(finalists) - evaluated_count
                if missing_count:
                    warnings.append(
                        f"AI 验收只返回了 {evaluated_count}/{len(finalists)} 个候选，未覆盖的按相关度排在后面。"
                    )
        except Exception as exc:
            effective_sort = "relevance"
            warnings.append(f"模型验收失败，已按相关度排序：{exc}")

    ordered = sort_results(full_results, effective_sort)
    final: list[dict] = []
    for rank, result in enumerate(ordered[:20], start=1):
        result.pop("readme_text", None)
        result["rank"] = rank
        final.append(result)

    stats = {
        "queries": [lane["label"] for lane in lanes],
        "lanes": _lane_stats(lanes),
        "queries_run": searches_run,
        "candidates": len(candidates),
        "readme_fetched": sum(1 for result in full_results if result["readme_found"]),
        "ai_used": ai_used,
        "embedding_used": semantic_used,
        "sort_mode": effective_sort,
        "sort_label": sort_label(effective_sort),
        "sort_requested": requested_sort,
        "elapsed_ms": int((time.time() - started) * 1000),
    }
    result = {
        "query": query,
        "profile": profile,
        "results": final,
        "warnings": warnings,
        "stats": stats,
    }
    try:
        cache.log_search(query, profile, result)
    except Exception:
        pass
    return result
