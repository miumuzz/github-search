from __future__ import annotations

import math
from datetime import datetime, timezone

from .textutil import extract_evidence, term_in_text

DEFAULT_SORT_MODE = "balanced"
# 排序模式只改变“综合排序分”的权重；相关性（relevance）本身始终是纯匹配分。
SORT_MODES = {
    "balanced": {
        "label": "综合排序",
        "weights": {
            "relevance": 0.55,
            "freshness": 0.12,
            "docs": 0.08,
            "license": 0.08,
            "popularity": 0.10,
            "rrf": 0.07,
        },
    },
    "relevance": {
        "label": "相关度最高",
        "weights": {
            "relevance": 0.82,
            "freshness": 0.05,
            "docs": 0.04,
            "license": 0.04,
            "popularity": 0.0,
            "rrf": 0.05,
        },
    },
    "stars": {
        "label": "Star 加权",
        "weights": {
            "relevance": 0.40,
            "freshness": 0.08,
            "docs": 0.05,
            "license": 0.05,
            "popularity": 0.35,
            "rrf": 0.07,
        },
    },
    "recent": {
        "label": "最近更新优先",
        "weights": {
            "relevance": 0.40,
            "freshness": 0.35,
            "docs": 0.07,
            "license": 0.06,
            "popularity": 0.05,
            "rrf": 0.07,
        },
    },
}


def normalize_sort_mode(value: str | None) -> str:
    return value if value in SORT_MODES else DEFAULT_SORT_MODE


def sort_label(value: str | None) -> str:
    return SORT_MODES[normalize_sort_mode(value)]["label"]


def sort_modes_payload() -> list[dict]:
    return [{"id": key, "label": entry["label"]} for key, entry in SORT_MODES.items()]


def rank_score(dimensions: dict, sort_mode: str = DEFAULT_SORT_MODE) -> float:
    """按所选排序模式的权重，把各维度合成 0..100 的排序分；缺失的维度不计入分母。"""
    mode = SORT_MODES[normalize_sort_mode(sort_mode)]
    total = 0.0
    weight_sum = 0.0
    for key, weight in mode["weights"].items():
        if weight <= 0 or key not in dimensions:
            continue
        total += float(dimensions[key]) * weight
        weight_sum += weight
    return (total / weight_sum) if weight_sum else 0.0


def build_terms(profile: dict) -> list[tuple[str, float]]:
    """把画像变成带权词项：keywords 权重最高，query 与 capabilities 较低。"""
    seen: dict[str, float] = {}

    def add(term, weight: float) -> None:
        if not isinstance(term, str):
            return
        text = term.strip().lower()
        if len(text) < 2:
            return
        seen[text] = max(seen.get(text, 0.0), weight)

    add(profile.get("query", ""), 0.5)
    for keyword in profile.get("keywords") or []:
        add(keyword, 1.0)
    for capability in profile.get("capabilities") or []:
        add(capability, 0.5)
    return sorted(seen.items(), key=lambda pair: -pair[1])


def match_score(terms: list[tuple[str, float]], repo: dict, readme: str) -> float:
    """纯词面相关性：每个词项取它命中的最高权重字段，再按词项权重加权。"""
    if not terms:
        return 0.0
    fields = [
        (repo.get("full_name", "").replace("-", " ").replace("_", " "), 1.0),
        (repo.get("description") or "", 0.8),
        (" ".join(repo.get("topics") or []), 0.8),
        (readme or "", 0.6),
    ]
    total = 0.0
    max_total = 0.0
    for term, weight in terms:
        max_total += weight
        lower = term.lower()
        best = 0.0
        for value, field_weight in fields:
            if value and term_in_text(lower, value.lower()):
                best = max(best, field_weight)
        total += weight * best
    return (100.0 * total / max_total) if max_total else 0.0


def _parse_date(value: str):
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _days_since(value: str) -> int | None:
    dt = _parse_date(value or "")
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - dt).days


def freshness_score(repo: dict) -> float:
    if repo.get("archived"):
        return 0.0
    days = _days_since(repo.get("pushed_at") or "")
    if days is None:
        return 0.0
    if days <= 90:
        return 100.0
    if days <= 365:
        return 80.0
    if days <= 730:
        return 50.0
    if days <= 1460:
        return 20.0
    return 0.0


def license_required(profile: dict) -> bool:
    text = " ".join(str(x) for x in (profile.get("constraints") or [])) + " " + str(profile.get("query", ""))
    lowered = text.lower()
    return "开源" in text or "open source" in lowered or "license" in lowered or "许可证" in text


def verdict_for(score: float) -> str:
    if score >= 70:
        return "strong"
    if score >= 50:
        return "solid"
    if score >= 35:
        return "weak"
    return "low"


def score_repo(
    profile: dict,
    repo: dict,
    readme: str = "",
    readme_found: bool = False,
    rrf_norm: float = 0.0,
    semantic: float | None = None,
    semantic_weight: float = 0.15,
    sort_mode: str = DEFAULT_SORT_MODE,
) -> dict:
    terms = build_terms(profile)
    match = match_score(terms, repo, readme)
    if semantic is None:
        relevance = match
    else:
        weight = max(0.0, min(1.0, float(semantic_weight)))
        relevance = (1.0 - weight) * match + weight * max(0.0, min(100.0, float(semantic)))
    fresh = freshness_score(repo)
    docs = 100.0 if (readme_found and len(readme) >= 400) else (50.0 if readme_found else 0.0)
    lic = 100.0 if repo.get("license") else 0.0
    popularity = min(100.0, math.log10(repo.get("stars", 0) + 1) / math.log10(50001) * 100)
    dimensions = {
        "match": round(match, 1),
        "relevance": round(relevance, 1),
        "freshness": round(fresh, 1),
        "docs": round(docs, 1),
        "license": round(lic, 1),
        "popularity": round(popularity, 1),
        "rrf": round(max(0.0, min(1.0, rrf_norm)) * 100, 1),
    }
    if semantic is not None:
        dimensions["semantic"] = round(max(0.0, min(100.0, float(semantic))), 1)
    score = rank_score(dimensions, sort_mode)
    if repo.get("archived"):
        score *= 0.6
    if license_required(profile) and not repo.get("license"):
        score *= 0.8
    score = max(0.0, min(100.0, score))
    mode = normalize_sort_mode(sort_mode)

    pushed_days = _days_since(repo.get("pushed_at") or "")
    created_days = _days_since(repo.get("created_at") or "")

    flags: list[str] = []
    if repo.get("archived"):
        flags.append("已归档")
    if not repo.get("license"):
        flags.append("无开源许可证" if license_required(profile) else "无许可证")
    if pushed_days is not None and pushed_days > 730:
        flags.append("超过两年未更新")
    elif pushed_days is not None and pushed_days > 365:
        flags.append("超过一年未更新")
    if created_days is not None and created_days <= 30:
        flags.append("仓库不足 30 天")
    if not readme_found:
        flags.append("未获取到 README")

    haystack = " ".join(
        [
            repo.get("full_name", ""),
            repo.get("description") or "",
            " ".join(repo.get("topics") or []),
            (readme or "")[:6000],
        ]
    ).lower()
    matched = [term for term, _ in terms if term_in_text(term, haystack)]
    reasons: list[str] = []
    if matched:
        reasons.append("命中关键词：" + "、".join(matched[:4]))
    if repo.get("license"):
        reasons.append("许可证：" + str(repo["license"]))
    elif license_required(profile):
        reasons.append("没有开源许可证（可能不符合“开源”要求）")
    if repo.get("archived"):
        reasons.append("已归档")
    if not readme_found:
        reasons.append("没有抓到 README，证据只来自元数据")
    if semantic is not None:
        reasons.append(f"语义相似度：{max(0.0, min(100.0, float(semantic))):.0f}")
    return {
        "score": round(score, 1),
        "relevance_score": round(relevance, 1),
        "match_score": round(match, 1),
        "freshness_score": round(fresh, 1),
        "license_score": round(lic, 1),
        "docs_score": round(docs, 1),
        "popularity_score": round(popularity, 1),
        "semantic_score": round(semantic, 1) if semantic is not None else None,
        "sort_mode": mode,
        "rrf_norm": round(max(0.0, min(1.0, rrf_norm)), 3),
        "dimensions": dimensions,
        "flags": flags,
        "verdict": verdict_for(relevance),
        "reasons": reasons,
        "evidence": extract_evidence(readme, terms),
    }
