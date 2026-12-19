"""以仓找仓：给定 seed owner/repo，找相似 / 替代 / 相关项目。

召回：seed 的 topics、描述关键词（主题查询）、README 里提到 seed 名字的仓库；
打分：topic 重叠 + 关键词命中 + 提及 + 活跃度/许可证/热度（弱信号）+ RRF。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

from .cache import Cache
from .config import Config
from .github import GitHubClient, GitHubError, RateLimitError
from .ranking import (
    _days_since,
    build_terms,
    freshness_score,
    match_score,
    normalize_sort_mode,
    rank_score,
    sort_label,
    verdict_for,
)
from .textutil import clean_readme, extract_evidence, readme_excerpt, term_in_text

STOPWORDS = {
    "the", "and", "for", "with", "free", "open", "source", "from", "this", "that",
    "your", "you", "are", "is", "of", "to", "in", "on", "a", "an", "or", "by", "it",
    "be", "as", "at", "fast", "modern", "simple", "lightweight", "easy", "based",
    "app", "application", "tool", "project", "library", "using", "built", "written",
    "powered", "platform", "all", "new", "high", "quality", "self", "hosted",
}


def parse_seed(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("请填写 owner/repo 或 GitHub 仓库 URL")
    if raw.startswith("http://") or raw.startswith("https://"):
        parts = [p for p in urlparse(raw).path.split("/") if p]
        if len(parts) >= 2:
            raw = f"{parts[0]}/{parts[1]}"
    raw = raw.replace("git@github.com:", "").strip().rstrip("/")
    if raw.endswith(".git"):
        raw = raw[:-4]
    parts = raw.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("格式应为 owner/repo（例如 navidrome/navidrome）")
    return f"{parts[0]}/{parts[1]}"


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        item = (item or "").strip()
        if item and item not in out:
            out.append(item)
    return out


def _seed_keywords(seed: dict) -> list[str]:
    keywords: list[str] = []
    for topic in seed.get("topics") or []:
        phrase = str(topic).replace("-", " ").replace("_", " ").strip()
        if phrase:
            keywords.append(phrase)
    import re

    words = re.findall(r"[A-Za-z][A-Za-z0-9+#.]{2,}", seed.get("description") or "")
    for word in words:
        lowered = word.lower()
        if lowered not in STOPWORDS:
            keywords.append(lowered)
    name = seed.get("full_name", "").split("/")[-1]
    if name:
        keywords.extend([p.lower() for p in re.split(r"[-_]", name) if len(p) >= 3])
    if not keywords:
        description = (seed.get("description") or "").strip()
        if description:
            keywords.append(description[:40])
    return _dedupe(keywords)[:16]


def _seed_profile(seed: dict) -> dict:
    keywords = _seed_keywords(seed)
    return {
        "query": seed.get("description") or seed.get("full_name") or "",
        "intent": seed.get("description") or "",
        "capabilities": list(seed.get("topics") or []),
        "constraints": [],
        "exclude": [],
        "keywords": keywords,
        "github_queries": [],
        "source": "seed",
    }


def _build_lanes(seed: dict, profile: dict, budget: int) -> list[dict]:
    lanes: list[dict] = []
    seen: set[tuple[str, str | None]] = set()

    def add(label: str, query: str, sort: str | None = None) -> None:
        if len(lanes) >= budget:
            return
        key = (query, sort)
        if key in seen:
            return
        seen.add(key)
        lanes.append({"label": label, "query": query, "sort": sort})

    topics = [str(t) for t in (seed.get("topics") or []) if t]
    for topic in topics[:3]:
        add(f"topic:{topic}", f"topic:{topic}")

    keywords = [k for k in (profile.get("keywords") or []) if k]
    selected_phrases = {t.replace("-", " ").replace("_", " ") for t in topics[:3]}
    name = (seed.get("full_name") or "").split("/")[-1]
    name_lower = name.lower()
    query_words: list[str] = []
    for keyword in keywords:
        if keyword in selected_phrases:
            continue
        for word in keyword.split():
            if word.lower() == name_lower or word in query_words:
                continue
            query_words.append(word)
        if len(query_words) >= 2:
            break
    if query_words:
        query = " ".join(query_words[:2])
        add(f"关键词：{query}", query)

    if len(name) >= 4 and name_lower not in STOPWORDS:
        add(f"提到 {name}", f'"{name}" in:readme')

    # budget 还有剩余时，把没进前 3 的 topic 也补进来
    for topic in topics[3:]:
        add(f"topic:{topic}", f"topic:{topic}")

    if not lanes:
        add(seed.get("full_name") or "github", seed.get("full_name") or "github")
    return lanes


def _contains_phrase(text: str, phrase: str) -> bool:
    phrase = (phrase or "").strip().lower()
    if not phrase:
        return False
    if phrase in text:
        return True
    if phrase.replace("-", " ").isalpha():
        spaced = phrase.replace("-", " ").replace("_", " ")
        if spaced in text:
            return True
    return term_in_text(phrase, text)


def _mention_score(seed: dict, repo: dict, readme: str, name: str) -> float:
    haystack = " ".join(
        [
            repo.get("description") or "",
            " ".join(repo.get("topics") or []),
            readme or "",
        ]
    ).lower()
    full = (seed.get("full_name") or "").lower()
    if full and full in haystack:
        return 100.0
    if name and len(name) >= 4 and name.lower() not in STOPWORDS and _contains_phrase(haystack, name):
        return 100.0
    return 0.0


def _rrf_normalize(candidates: dict[str, dict], k: int = 60) -> dict[str, float]:
    raw = {
        name: sum(1.0 / (k + lane["rank"]) for lane in repo.get("lanes", []))
        for name, repo in candidates.items()
    }
    max_raw = max(raw.values(), default=0.0)
    if max_raw <= 0:
        return {}
    return {name: value / max_raw for name, value in raw.items()}


def _similarity(
    seed: dict,
    repo: dict,
    readme: str,
    readme_found: bool,
    rrf_norm: float,
    terms: list[tuple[str, float]],
    seed_topics: set[str],
    sort_mode: str = "balanced",
) -> dict:
    repo_topics = {str(t).lower() for t in (repo.get("topics") or [])}
    overlap = sorted(seed_topics & repo_topics)
    topic_score = (100.0 * len(overlap) / len(seed_topics)) if seed_topics else 0.0
    keyword_score = match_score(terms, repo, readme)
    name = (seed.get("full_name") or "").split("/")[-1]
    mention_score = _mention_score(seed, repo, readme, name)
    fresh = freshness_score(repo)
    docs = 100.0 if (readme_found and len(readme) >= 400) else (50.0 if readme_found else 0.0)
    lic = 100.0 if repo.get("license") else 0.0
    import math

    popularity = min(100.0, math.log10(repo.get("stars", 0) + 1) / math.log10(50001) * 100)
    relevance_parts = [
        ("topic", topic_score, 0.40 if seed_topics else 0.0),
        ("keyword", keyword_score, 0.30),
        ("mention", mention_score, 0.15),
    ]
    relevance_weight = sum(weight for _, _, weight in relevance_parts)
    relevance = (
        sum(value * weight for _, value, weight in relevance_parts) / relevance_weight
        if relevance_weight
        else 0.0
    )
    dimensions = {
        "topic": round(topic_score, 1),
        "keyword": round(keyword_score, 1),
        "mention": round(mention_score, 1),
        "relevance": round(relevance, 1),
        "freshness": round(fresh, 1),
        "docs": round(docs, 1),
        "license": round(lic, 1),
        "popularity": round(popularity, 1),
        "rrf": round(max(0.0, min(1.0, rrf_norm)) * 100, 1),
    }
    score = rank_score(dimensions, sort_mode)
    if repo.get("archived"):
        score *= 0.6
    score = max(0.0, min(100.0, score))

    pushed_days = _days_since(repo.get("pushed_at") or "")
    created_days = _days_since(repo.get("created_at") or "")
    flags: list[str] = []
    if repo.get("archived"):
        flags.append("已归档")
    if not repo.get("license"):
        flags.append("无许可证")
    if pushed_days is not None and pushed_days > 730:
        flags.append("超过两年未更新")
    elif pushed_days is not None and pushed_days > 365:
        flags.append("超过一年未更新")
    if created_days is not None and created_days <= 30:
        flags.append("仓库不足 30 天")
    if not readme_found:
        flags.append("未获取到 README")
    if seed_topics and not overlap:
        flags.append("与种子仓库无 topic 重叠")
    if mention_score > 0 and readme and "fork" in (repo.get("description") or "").lower():
        flags.append("疑似 fork / 衍生项目")
    if "awesome" in (repo.get("full_name") or "").lower() or "awesome" in (repo.get("description") or "").lower():
        flags.append("清单 / 资源合集")

    reasons: list[str] = []
    if overlap:
        reasons.append("topic 重叠：" + "、".join(overlap[:5]))
    if keyword_score >= 10:
        matched_terms = [
            term
            for term, _ in terms
            if term_in_text(
                term,
                " ".join(
                    [
                        repo.get("full_name", ""),
                        repo.get("description") or "",
                        " ".join(repo.get("topics") or []),
                        (readme or "")[:6000],
                    ]
                ).lower(),
            )
        ]
        if matched_terms:
            reasons.append("关键词命中：" + "、".join(matched_terms[:4]))
    if mention_score > 0:
        reasons.append("描述/README 提到种子仓库 " + (seed.get("full_name") or ""))
    if len(repo.get("lanes", [])) > 1:
        reasons.insert(0, f"多路命中 {len(repo['lanes'])} 条路径：" + "、".join(repo["matched_queries"][:4]))
    if repo.get("license"):
        reasons.append("许可证：" + str(repo["license"]))
    if repo.get("archived"):
        reasons.append("已归档")
    if not readme_found:
        reasons.append("没有抓到 README，证据只来自元数据")

    evidence = extract_evidence(readme, terms)
    if mention_score > 0 and readme:
        needle = (seed.get("full_name") or "").lower()
        short = (seed.get("full_name") or "").split("/")[-1].lower()
        for raw_line in readme.splitlines():
            line = raw_line.strip()
            if len(line) < 6:
                continue
            lowered = line.lower()
            if (needle and needle in lowered) or (short and short in lowered):
                snippet = line[:240]
                if snippet not in evidence:
                    evidence.insert(0, snippet)
                break

    return {
        "score": round(score, 1),
        "relevance_score": round(relevance, 1),
        "sort_mode": normalize_sort_mode(sort_mode),
        "rrf_norm": round(max(0.0, min(1.0, rrf_norm)), 3),
        "dimensions": dimensions,
        "flags": flags,
        "verdict": verdict_for(relevance),
        "reasons": reasons,
        "evidence": evidence[:3],
    }


def run_similar(
    seed_value: str,
    config: Config | None = None,
    sort_mode: str = "balanced",
) -> dict:
    config = config or Config.from_env()
    sort_mode = normalize_sort_mode(sort_mode)
    started = time.time()
    seed_name = parse_seed(seed_value)
    warnings: list[str] = []
    cache = Cache(config.data_dir / "cache.db")
    gh = GitHubClient(config, cache)

    seed = gh.get_repo(seed_name)
    seed_topics = {str(t).lower() for t in (seed.get("topics") or [])}
    profile = _seed_profile(seed)
    terms = build_terms(profile)

    lane_budget = config.max_lanes if config.github_token else min(config.max_lanes, 6)
    lanes = _build_lanes(seed, profile, max(1, lane_budget))

    candidates: dict[str, dict] = {}
    searches_run = 0
    for lane in lanes:
        label = lane["label"]
        try:
            items, _total = gh.search_repos(
                lane["query"], per_page=config.per_query, sort=lane.get("sort")
            )
            searches_run += 1
        except RateLimitError as exc:
            warnings.append(f"GitHub 搜索限流，已停止继续搜索：{exc}")
            break
        except GitHubError as exc:
            warnings.append(f"搜索「{label}」失败：{exc}")
            continue
        for rank, item in enumerate(items, start=1):
            name = item.get("full_name")
            if not name or item.get("fork") or name.lower() == seed["full_name"].lower():
                continue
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
                {"label": label, "query": lane["query"], "sort": lane.get("sort"), "rank": rank}
            )

    rrf = _rrf_normalize(candidates)
    for name, repo in candidates.items():
        repo["rrf_norm"] = rrf.get(name, 0.0)

    if not candidates:
        warnings.append("没有找到相似候选。可能是种子仓库太新/太小众，或 GitHub 限流。")
        return {
            "mode": "similar",
            "seed": _public_seed(seed),
            "query": f"similar:{seed['full_name']}",
            "results": [],
            "warnings": warnings,
            "stats": {
                "queries": [lane["label"] for lane in lanes],
                "lanes": lanes,
                "queries_run": searches_run,
                "candidates": 0,
                "readme_fetched": 0,
                "sort_mode": sort_mode,
                "sort_label": sort_label(sort_mode),
                "elapsed_ms": int((time.time() - started) * 1000),
            },
        }

    pre: list[tuple[float, dict]] = []
    for repo in candidates.values():
        scored = _similarity(
            seed, repo, "", False, repo.get("rrf_norm", 0.0), terms, seed_topics, sort_mode
        )
        pre.append((scored["score"], repo))
    pre.sort(key=lambda pair: pair[0], reverse=True)
    top_repos = [repo for _, repo in pre[: config.readme_top]]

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

    full_results: list[dict] = []
    for repo in top_repos:
        readme = clean_readme(readme_map.get(repo["full_name"], ""), limit=config.max_readme_chars)
        scored = _similarity(
            seed,
            repo,
            readme,
            bool(readme),
            repo.get("rrf_norm", 0.0),
            terms,
            seed_topics,
            sort_mode,
        )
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
                "relevance_score": scored["relevance_score"],
                "rule_score": scored["score"],
                "score": scored["score"],
                "dimensions": scored["dimensions"],
                "flags": scored["flags"],
                "verdict": scored["verdict"],
                "reasons": scored["reasons"],
                "evidence": scored["evidence"],
                "readme_found": bool(readme),
                "readme_excerpt": readme_excerpt(readme, 1500),
                "ai": None,
            }
        )
    full_results.sort(key=lambda item: item["score"], reverse=True)

    final: list[dict] = []
    for rank, result in enumerate(full_results[:20], start=1):
        result["rank"] = rank
        final.append(result)

    stats = {
        "queries": [lane["label"] for lane in lanes],
        "lanes": lanes,
        "queries_run": searches_run,
        "candidates": len(candidates),
        "readme_fetched": sum(1 for result in full_results if result["readme_found"]),
        "sort_mode": sort_mode,
        "sort_label": sort_label(sort_mode),
        "elapsed_ms": int((time.time() - started) * 1000),
    }
    return {
        "mode": "similar",
        "seed": _public_seed(seed),
        "query": f"similar:{seed['full_name']}",
        "profile": {
            "intent": f"与 {seed['full_name']} 相似/相关的项目",
            "capabilities": seed.get("topics") or [],
            "keywords": profile.get("keywords") or [],
            "github_queries": [lane["query"] for lane in lanes],
            "source": "seed",
        },
        "results": final,
        "warnings": warnings,
        "stats": stats,
    }


def _public_seed(seed: dict) -> dict:
    return {
        key: seed.get(key)
        for key in (
            "full_name",
            "html_url",
            "description",
            "topics",
            "stars",
            "forks",
            "language",
            "license",
            "pushed_at",
            "archived",
        )
    }
