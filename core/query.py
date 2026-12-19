from __future__ import annotations

import re

from .textutil import has_cjk, split_keywords

# 规则模式（无 LLM）下，从中文需求里抽取的常见技术词 → 英文。
# 只做最常见的中性词，不针对任何具体查询；有 LLM 时这些词由模型生成。
GLOSSARY = {
    "音乐": "music",
    "播放器": "player",
    "视频": "video",
    "音频": "audio",
    "图片": "image",
    "图像": "image",
    "文件夹": "folder",
    "文件": "file",
    "下载": "download",
    "上传": "upload",
    "搜索": "search",
    "检索": "search",
    "爬虫": "crawler",
    "浏览器": "browser",
    "阅读器": "reader",
    "笔记": "notes",
    "编辑器": "editor",
    "插件": "plugin",
    "扩展": "extension",
    "桌面": "desktop",
    "手机": "mobile",
    "命令行": "cli",
    "终端": "terminal",
    "游戏": "game",
    "数据库": "database",
    "服务器": "server",
    "客户端": "client",
    "框架": "framework",
    "库": "library",
    "管理": "management",
    "系统": "system",
    "生成": "generate",
    "转换": "convert",
    "压缩": "compress",
    "加密": "encrypt",
    "同步": "sync",
    "备份": "backup",
    "播放": "play",
    "识别": "recognize",
    "翻译": "translate",
    "字幕": "subtitle",
    "文档": "document",
    "博客": "blog",
    "主题": "theme",
    "日历": "calendar",
    "地图": "map",
    "聊天": "chat",
    "消息": "message",
    "密码": "password",
    "自动": "automatic",
    "定时": "schedule",
    "监控": "monitor",
    "测试": "test",
    "部署": "deploy",
    "打包": "package",
    "抓取": "fetch",
    "代理": "proxy",
    "网络": "network",
    "安全": "security",
    "算法": "algorithm",
    "可视化": "visualization",
    "图表": "chart",
    "表格": "table",
    "表单": "form",
    "邮件": "email",
    "通知": "notification",
    "语音": "voice",
}

_GLOSSARY_KEYS = sorted(GLOSSARY, key=len, reverse=True)

CONSTRAINT_PATTERNS = [
    ("开源", "开源（需要开源许可证）"),
    ("免费", "免费使用"),
]

# 这些词对检索没有区分度；仅移除多字词，避免误伤“上传”之类的词。
FILLERS = sorted(
    [
        "我想找",
        "帮我找",
        "帮我",
        "有没有人",
        "有没有",
        "推荐",
        "一个",
        "一些",
        "这种",
        "这类",
        "类似的",
        "做过",
        "可以",
        "能用",
        "支持",
        "实现",
        "方案",
        "东西",
        "相关",
        "关于",
        "项目",
        "仓库",
        "工具",
        "软件",
        "程序",
        "应用",
        "的",
    ],
    key=len,
    reverse=True,
)

_ASCII_TOKEN = re.compile(r"[A-Za-z0-9+#._-]+")
_PUNCT = re.compile(r"[，。！？、,.!?;；:：()（）\[\]【】\"'`]")


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        item = (item or "").strip()
        if item and item not in out:
            out.append(item)
    return out


def rule_profile(query: str) -> dict:
    """无 LLM 时的兜底：内置词表翻译 + 原词查询。质量有限但可用。"""
    original = query.strip()
    constraints = [label for word, label in CONSTRAINT_PATTERNS if word in original]

    cleaned = re.sub(r"github\s*上", "github", original, flags=re.I)
    for filler in FILLERS:
        cleaned = cleaned.replace(filler, " ")
    for word, _ in CONSTRAINT_PATTERNS:
        cleaned = cleaned.replace(word, " ")
    cleaned = _PUNCT.sub(" ", cleaned)
    chunks = [chunk for chunk in cleaned.split() if chunk]

    ascii_terms: list[str] = []
    for chunk in chunks:
        ascii_terms.extend(_ASCII_TOKEN.findall(chunk))
    cjk_chunks = [chunk for chunk in chunks if has_cjk(chunk)]

    # 最长匹配，避免“文件夹”同时被“文件”命中；按出现位置排序，保持语序
    remaining = original
    found: list[tuple[int, str]] = []
    for word in _GLOSSARY_KEYS:
        while True:
            index = remaining.find(word)
            if index < 0:
                break
            found.append((index, GLOSSARY[word]))
            remaining = remaining[:index] + (" " * len(word)) + remaining[index + len(word):]
    found.sort(key=lambda pair: pair[0])
    translated = _dedupe([english for _, english in found])

    en_terms = _dedupe(ascii_terms + translated)
    en_query = " ".join(en_terms)
    zh_query = " ".join(_dedupe(ascii_terms + cjk_chunks))

    queries: list[str] = []
    if en_query:
        queries.append(en_query)
    if zh_query and zh_query.lower() != en_query.lower():
        queries.append(zh_query)
    if en_query:
        queries.append(en_query + " in:name,description,readme")

    keywords: list[str] = []
    if en_query:
        keywords.append(en_query)
    if zh_query:
        keywords.append(zh_query)
    if len(en_terms) > 1:
        keywords.extend(en_terms)
    keywords = _dedupe([k for k in keywords if len(k) >= 2])

    return {
        "query": original,
        "intent": original,
        "capabilities": [],
        "constraints": constraints,
        "exclude": [],
        "keywords": keywords[:16],
        "github_queries": _dedupe(queries)[:4],
        "source": "rules",
    }


def _as_str_list(value, max_items: int) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        if isinstance(item, (str, int, float)):
            text = str(item).strip()
            if text and text not in out:
                out.append(text[:200])
        if len(out) >= max_items:
            break
    return out


def sanitize_profile(data, query: str, source: str = "llm") -> dict | None:
    if not isinstance(data, dict):
        return None
    profile = {
        "query": query,
        "intent": str(data.get("intent") or query).strip()[:300],
        "capabilities": _as_str_list(data.get("capabilities"), 8),
        "constraints": _as_str_list(data.get("constraints"), 6),
        "exclude": _as_str_list(data.get("exclude"), 8),
        "keywords": _as_str_list(data.get("keywords"), 16),
        "github_queries": _as_str_list(data.get("github_queries"), 6),
        "source": source,
    }
    profile["github_queries"] = [q[:120] for q in profile["github_queries"] if len(q) >= 2]
    if not profile["github_queries"]:
        profile["github_queries"] = [k[:120] for k in profile["keywords"][:3]]
    if not profile["github_queries"]:
        profile["github_queries"] = [query[:120]]
    return profile


def build_profile(query: str, llm=None) -> tuple[dict, list[str]]:
    """有 LLM 用 LLM 生成查询画像，失败则回退规则。"""
    warnings: list[str] = []
    if llm is not None and getattr(llm, "configured", False):
        try:
            data = llm.build_profile(query)
            profile = sanitize_profile(data, query, source="llm")
            if profile is not None:
                return profile, warnings
            warnings.append("模型返回的查询画像格式不对，改用规则")
        except Exception as exc:
            warnings.append(f"模型生成查询画像失败，改用规则：{exc}")
    return rule_profile(query), warnings


def add_extra_keywords(profile: dict, text: str) -> dict:
    extras = split_keywords(text)
    if not extras:
        return profile
    profile = dict(profile)
    profile["keywords"] = _dedupe(extras + list(profile.get("keywords") or []))[:16]
    # 用户手动补充的词优先作为查询
    profile["github_queries"] = _dedupe(extras + list(profile.get("github_queries") or []))[:8]
    return profile


TOPIC_STOPWORDS = {
    "github", "git", "search", "repo", "repository", "project", "tool", "cli",
    "web", "app", "ai", "software", "code", "open", "source", "free", "library",
    "framework", "plugin", "api",
}


def topic_slug(keyword: str) -> str | None:
    """把 "music player" 变成 GitHub topic 风格的 "music-player"；含限定符/CJK 则放弃。"""
    if not keyword or has_cjk(keyword):
        return None
    parts = re.findall(r"[a-z0-9]+", keyword.lower())
    if not parts or len(parts) > 3:
        return None
    return "-".join(parts)


def build_lanes(profile: dict, budget: int = 6) -> list[dict]:
    """把查询画像扩展成多路检索计划（label / query / API sort）。

    路数预算有限（匿名限流 10 次/分钟），优先级：
    1) 前三条画像查询按 GitHub 相关度（用满 LLM 生成的同义/限定查询）；
    2) 第一条的 stars 排序（补大项目）；
    3) 最多两条 topic 查询（维护者自己打的标签）；
    4) 一条 in:readme 查询（补只在 README 里提到关键词的仓库）；
    5) 第一条的 updated 排序（补近期活跃）。
    """
    queries = [q.strip() for q in (profile.get("github_queries") or []) if str(q).strip()]
    if not queries:
        queries = [str(profile.get("query") or "").strip()]
    base: list[str] = []
    for q in queries:
        if q and q not in base:
            base.append(q)
    base = base[:3]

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

    for q in base:
        add(q, q)
    first = base[0] if base else ""
    if first:
        add(f"{first} · 按 star", first, "stars")

    topics: list[str] = []
    for keyword in profile.get("keywords") or []:
        slug = topic_slug(str(keyword))
        if slug and slug not in topics and slug not in TOPIC_STOPWORDS:
            topics.append(slug)
    if not topics:
        for q in base:
            slug = topic_slug(q)
            if slug and slug not in TOPIC_STOPWORDS:
                topics.append(slug)
                break
    for topic in topics[:2]:
        add(f"topic:{topic} · 按 star", f"topic:{topic}", "stars")

    for q in base[1:] + base[:1]:
        if "in:" not in q:
            add(f"{q} · in:readme", f"{q} in:readme")
            break

    if first:
        add(f"{first} · 按更新", first, "updated")

    return lanes
