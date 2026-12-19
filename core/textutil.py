from __future__ import annotations

import html
import re

CJK_CLASS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
CJK_RE = re.compile(f"[{CJK_CLASS}]")
TERM_PART_RE = re.compile(f"[a-z0-9+#._-]+|[{CJK_CLASS}]+")


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def clean_readme(text: str, limit: int = 12000) -> str:
    """去掉 HTML 注释、图片/徽章、HTML 标签，压缩空白，截断。"""
    text = text or ""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()[:limit]


def _part_in_text(part: str, text: str) -> bool:
    """单个词项匹配。CJK：整串或 bigram 覆盖；ASCII：词边界匹配。"""
    if has_cjk(part):
        if len(part) <= 2:
            return part in text
        chars = list(part)
        bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
        hit = sum(1 for b in bigrams if b in text)
        return hit / len(bigrams) >= 0.6
    pattern = r"(?<![a-z0-9])" + re.escape(part) + r"(?![a-z0-9])"
    return re.search(pattern, text) is not None


def term_in_text(term: str, text_lower: str) -> bool:
    """term 是否命中文本（输入均已转小写）。"""
    term = (term or "").lower().strip()
    if not term:
        return False
    if " " in term and term in text_lower:
        return True
    parts = TERM_PART_RE.findall(term)
    if not parts:
        return term in text_lower
    if len(parts) == 1 and has_cjk(parts[0]) and parts[0] in text_lower:
        return True
    return all(_part_in_text(part, text_lower) for part in parts)


def readme_excerpt(text: str, limit: int = 1500) -> str:
    """README 摘录：文本里有中文时，优先从中文内容段落开始截取，否则从开头截取。"""
    text = text or ""
    if not has_cjk(text):
        return text[:limit]
    lines = text.splitlines()
    start = None
    for index, raw in enumerate(lines):
        stripped = raw.strip()
        if len(stripped) < 12:
            continue
        if len(CJK_RE.findall(stripped)) >= 6:
            start = index
            break
    if start is None:
        for index, raw in enumerate(lines):
            if has_cjk(raw):
                start = index
                break
    if start is None:
        return text[:limit]
    # 把紧邻在中文段前面的 Markdown 标题一起带上，阅读更完整（允许中间隔着空行）
    heading_index = start - 1
    while heading_index >= 0 and not lines[heading_index].strip():
        heading_index -= 1
    if heading_index >= 0 and lines[heading_index].strip().startswith("#"):
        start = heading_index
    return "\n".join(lines[start:]).strip()[:limit]


def extract_evidence(readme: str, terms: list[tuple[str, float]], max_lines: int = 2) -> list[str]:
    """从 README 里摘出命中关键词的原句，作为可点开链接之外的证据；有中文时优先中文。"""
    if not readme:
        return []
    lines: list[str] = []
    for raw in readme.splitlines():
        line = raw.strip().strip("#>*`-_ \t")
        if len(line) >= 6:
            lines.append(line)

    def collect(prefer_chinese: bool) -> list[str]:
        found: list[str] = []
        for line in lines:
            if prefer_chinese and not has_cjk(line):
                continue
            lower = line.lower()
            if any(term_in_text(term, lower) for term, _ in terms):
                snippet = line[:240]
                if snippet not in found:
                    found.append(snippet)
            if len(found) >= max_lines:
                break
        return found

    hits = collect(True) if has_cjk(readme) else []
    if not hits:
        hits = collect(False)
    if not hits:
        for raw in readme.splitlines():
            line = raw.strip()
            if len(line) >= 24 and not line.startswith(("http", "[![")):
                hits.append(line[:240])
                break
    return hits[:max_lines]


def split_keywords(value: str) -> list[str]:
    parts = re.split(r"[,，;；\n]+", value or "")
    return [p.strip() for p in parts if p.strip()]
