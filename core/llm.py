from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

from .config import Config
from .textutil import readme_excerpt


class LLMError(RuntimeError):
    pass


PROFILE_SYSTEM = (
    "你是 GitHub 仓库检索的查询规划器。用户用自然语言描述想找的开源项目。"
    "把需求拆成可检索的能力点，生成少量高召回的 GitHub 仓库搜索查询。"
    "只输出 JSON，不要输出解释或 Markdown。"
)

PROFILE_USER_TEMPLATE = """用户需求：{query}

请输出如下 JSON 对象：
{{
  "intent": "一句话说明用户真正想找什么",
  "capabilities": ["能力点 1", "能力点 2"],
  "constraints": ["硬性约束，如 开源许可证、免费、平台、语言"],
  "exclude": ["明确不要的东西或关键词"],
  "keywords": ["用于匹配 README 的关键词，优先英文，可多语言，最多 12 个"],
  "github_queries": ["3-4 条 GitHub 仓库搜索查询（按优先级排序）"]
}}

规则：
- github_queries 每条只放 1-4 个核心词，不要把很多词 AND 在一起；可用 in:name,description,readme（可组合）或 in:readme。前 3 条会被使用。
- 程序会自动派生 stars 排序、topic、in:readme 路；你只需要给出 3 条左右高信息量的基础查询。
- 至少给出英文查询；如果用户用中文，再加一条中文查询。覆盖不同说法和同义词。
- 不要把“免费”“开源”本身当关键词堆进查询；功能本身优先。
- 不要用 sort:stars，避免按热度偏置。
- 只输出 JSON。"""

RERANK_SYSTEM = (
    "你是 GitHub 仓库检索的验收员。根据用户需求和需求画像，判断每个候选仓库是否真正满足需求。"
    "只依据给出的描述、topics、README 摘录，不要凭空猜测；给不出证据时降低置信度。"
    "用户要的是“开源、免费”的项目时，注意许可证；star 多少不是匹配依据。"
    "只输出 JSON，不要输出解释或 Markdown。"
)

RERANK_USER_TEMPLATE = """用户需求：{query}

需求画像（JSON）：{profile}

候选仓库（JSON）：
{candidates}

请逐条判断，并只输出如下 JSON：
{{"results": [{{"id": "候选的 id（即 full_name）", "score": 0-100 的整数, "verdict": "match|maybe|reject", "reason": "中文一句话，说明为什么匹配或不匹配", "evidence": "README/描述中的原文短句，没有就给空字符串"}}]}}

要求：
- results 只包含确实给出的 id，不要编造。
- evidence 必须来自给出的描述或 README 摘录；没有证据就留空。
- 匹配程度优先看能力是否对上，不看 star。"""


def parse_json_text(text: str):
    """从模型输出中取出 JSON：支持裸 JSON、```json 代码块、前后带解释文字。"""
    text = (text or "").strip()
    if not text:
        raise ValueError("模型返回为空")
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("模型未返回 JSON")
    start = min(starts)
    stack: list[str] = []
    in_string = False
    escaped = False
    pairs = {"}": "{", "]": "["}
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack or pairs[ch] != stack[-1]:
                break
            stack.pop()
            if not stack:
                return json.loads(text[start : i + 1])
    raise ValueError("模型返回的 JSON 不完整")


class LLMClient:
    def __init__(self, config: Config):
        self.base_url = config.llm_base_url.strip()
        self.api_key = config.llm_api_key.strip()
        self.model = config.llm_model.strip()
        self.timeout = config.llm_timeout
        self.max_tokens_profile = config.llm_max_tokens_profile
        self.max_tokens_rerank = config.llm_max_tokens_rerank

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _endpoint(self) -> str:
        """兼容任意 OpenAI 兼容接口：base 可以只给域名、给到 /v1、或直接给完整 /chat/completions。"""
        base = self.base_url.rstrip("/")
        path = urlparse(base).path.rstrip("/")
        if path.endswith("/chat/completions"):
            return base
        if path:
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    def chat_json(self, system: str, user: str, max_tokens: int = 1500):
        if not self.configured:
            raise LLMError("未配置模型（需要 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL）")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "github-search-local/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = error.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            if error.code == 404:
                raise LLMError(
                    "模型接口返回 HTTP 404（可能是模型名不存在、当前 key 无权使用该模型，"
                    f"或接口地址不对；可在「设置」里点「获取模型列表」）：{detail}"
                ) from error
            raise LLMError(f"模型接口返回 HTTP {error.code}：{detail}") from error
        except Exception as error:
            raise LLMError(f"调用模型接口失败：{error}") from error
        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except ValueError as error:
            raise LLMError("模型接口返回的不是 JSON") from error
        try:
            choice = data["choices"][0]
            message = choice["message"]
            content = message["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise LLMError("模型接口返回结构不符合 OpenAI Chat Completions") from error
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        finish_reason = str(choice.get("finish_reason") or "unknown")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        completion_tokens = usage.get("completion_tokens")
        reasoning_chars = len(str(message.get("reasoning_content") or ""))
        try:
            return parse_json_text(str(content or ""))
        except ValueError as error:
            detail = f"finish_reason={finish_reason}"
            if completion_tokens is not None:
                detail += f"，completion_tokens={completion_tokens}"
            if reasoning_chars:
                detail += f"，reasoning_chars={reasoning_chars}"
            hint = ""
            if finish_reason == "length" or not str(content or "").strip():
                hint = "；可能是输出 token 上限太小，可调大 LLM_MAX_TOKENS_RERANK 后重试"
            raise LLMError(f"{error}（{detail}{hint}）") from error

    def build_profile(self, query: str) -> dict:
        return self.chat_json(
            PROFILE_SYSTEM,
            PROFILE_USER_TEMPLATE.format(query=query),
            max_tokens=self.max_tokens_profile,
        )

    def rerank(self, query: str, profile: dict, candidates: list[dict]) -> list[dict]:
        compact_profile = {
            key: profile.get(key)
            for key in ("intent", "capabilities", "constraints", "exclude", "keywords")
        }
        compact_candidates = []
        for candidate in candidates:
            compact_candidates.append(
                {
                    "id": candidate["full_name"],
                    "name": candidate["full_name"],
                    "description": (candidate.get("description") or "")[:300],
                    "topics": (candidate.get("topics") or [])[:8],
                    "language": candidate.get("language") or "",
                    "stars": candidate.get("stars", 0),
                    "license": candidate.get("license") or "",
                    "updated": (candidate.get("pushed_at") or "")[:10],
                    "flags": candidate.get("flags") or [],
                    "readme_excerpt": readme_excerpt(candidate.get("readme_text") or "", 1200),
                }
            )
        result = self.chat_json(
            RERANK_SYSTEM,
            RERANK_USER_TEMPLATE.format(
                query=query,
                profile=json.dumps(compact_profile, ensure_ascii=False),
                candidates=json.dumps(compact_candidates, ensure_ascii=False),
            ),
            max_tokens=self.max_tokens_rerank,
        )
        if isinstance(result, dict):
            items = result.get("results")
        elif isinstance(result, list):
            items = result
        else:
            items = None
        if not isinstance(items, list):
            raise LLMError("模型验收返回缺少 results 数组")
        return [item for item in items if isinstance(item, dict)]
