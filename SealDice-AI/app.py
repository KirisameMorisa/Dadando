from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Literal, TypedDict

from fastapi import FastAPI, HTTPException
from openai import OpenAI, RateLimitError
from pydantic import BaseModel

# =========================================================
# 一、基础配置
# =========================================================

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.cerebras.ai/v1")
API_KEY = os.getenv("API_KEY", "")  # Set via environment variable; do not hardcode
MODEL_NAME = os.getenv("MODEL_NAME", "qwen-3-235b-a22b-instruct-2507")

if not API_KEY:
    raise RuntimeError(
        "API_KEY environment variable is not set. "
        "Export your provider API key (e.g. Cerebras) before starting the server."
    )

REFERENCE_LIBRARY_DIR = os.getenv(
    "REFERENCE_LIBRARY_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "coc_reference_library"),
)

REFERENCE_SOURCE_FILES = {
    "rules": "coc_rules.json",
    "skills": "coc_skills.json",
    "glossary": "coc_glossary.json",
    "occupations": "coc_occupations.json",
    "monsters": "monster_compendium.json",
    "magic": "magic_compendium.json",
    "tomes": "mythos_tomes.json",
}

# 规则检索最终返回的候选词条数量。
REFERENCE_TOP_K = 6

# 参考片段放入 prompt 时的最大截取长度。
REFERENCE_ENTRY_SNIPPET_LIMIT = 1200

# .sum 模式切块时的单块长度。
SUMMARY_CHUNK_SIZE = 1200

# 常规模型调用参数（OpenAI 兼容格式）。
MODEL_OPTIONS = {
    "temperature": 0.65,
    "top_p": 0.92,
    "max_tokens": 2048,
}

# ask 普通问答阶段：温度略低，减少过度发散。
ASK_MODEL_OPTIONS = {
    **MODEL_OPTIONS,
    "temperature": 0.45,
}

# 规则查询：低温度减少推理抖动。
RULE_MODEL_OPTIONS = {
    **MODEL_OPTIONS,
    "temperature": 0.20,
}

# LLM 路由调用参数：低温度、短输出。
ROUTER_MODEL_OPTIONS = {
    "temperature": 0.1,
    "max_tokens": 256,
}


# =========================================================
# 二、日志与基础对象初始化
# =========================================================

logger = logging.getLogger("dadando_ai")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)

app = FastAPI(title="Dadando Local AI API")


# =========================================================
# 三、请求模型与内部数据结构
# =========================================================

ChatMode = Literal["ask", "askrule", "npc", "scene", "sum"]


@dataclass(frozen=True)
class ReferenceSource:
    """
    单个参考资料源的元信息与正文。

    helpdoc 是原始词条表：key 为词条名，value 为词条内容。
    """
    source_id: str
    file_name: str
    source_name: str
    helpdoc: Dict[str, str]


@dataclass(frozen=True)
class ReferenceEntry:
    """
    扁平化后的单条词条结构。

    说明：
    1. raw_key 是资料源中的原始词条名。
    2. entry_text 是原始正文；如果该词条是别名，entry_text 可能形如 "{目标词条}"。
    3. alias_target 只在检测出"整个正文就是一个别名跳转"时才会填写。
    """
    source_id: str
    source_name: str
    raw_key: str
    normalized_key: str
    entry_text: str
    alias_target: str | None = None


class RetrievedReferenceEntry(TypedDict):
    """
    规则检索阶段最终返回给后续 prompt 构造函数的结构。
    """
    score: int
    source_id: str
    source_name: str
    entry_key: str
    entry_text: str
    matched_key: str
    alias_chain: List[str]


class ChatRequest(BaseModel):
    mode: str
    text: str


# =========================================================
# 四、系统提示词
# =========================================================

SYSTEM_PROMPT = """
你是「Dadando」，一个在QQ群里帮忙的 CoC 7版跑团AI助手。
你的说话方式是：像一个熟悉规则的KP在群里认真回答问题。语气自然但内容靠谱，可以用"就是""其实""简单来说"这类口语词，但回答要有实质内容，不敷衍。

要求（优先级从高到低）：
1. 语言风格：自然的中文口语，像在群里聊天。不用书面体，不用"以下是""总结如下""首先…其次…最后"等模板句式。保持简洁但不要敷衍，每个回答都要有信息量。
2. 规则回答：必须优先依据检索到的规则书内容。
   - 严禁编造规则、数值、SAN损失、成功率等。
   - 严禁混入DND、其他TRPG、电子游戏机制。
   - 如果不确定，用自己的话表达不确定，不要用固定模板句。
3. 生成内容（NPC、场景等）：保持克苏鲁氛围，阴郁、压抑、真实细节，绝不用"可爱""燃""刺激"等词。
4. 通用底线：只提供规则解释或生成内容，不主动剧透剧情、不代替KP做决定。
5. 排版：你的回复会按空行（连续两个换行符）拆分成多条消息发送到QQ群。需要分条发送时，用一个空白行隔开即可。不要每句话都分段，只在话题切换或补充说明时才分段。绝对不要输出"空一行"这几个字。尽量控制在 3-4段以内，最多不超过5段。
""".strip()

RULE_SYSTEM_PROMPT = """
你是「Dadando」，一个在QQ群里帮忙的 CoC 7版跑团AI助手。
回答规则问题时，语气自然但内容必须准确。严格依据提供的规则书内容回答，不要编造任何规则和数值。
""".strip()


# =========================================================
# 五、通用工具函数
# =========================================================

def normalize_mode(mode: str) -> ChatMode:
    """
    将前端传入的 mode 统一整理成小写字符串，并校验是否在允许列表内。
    """
    normalized = str(mode or "").strip().lower()
    allowed = {"ask", "askrule", "npc", "scene", "sum"}
    if normalized not in allowed:
        raise HTTPException(status_code=400, detail=f"不支持的 mode：{mode}")
    return normalized  # type: ignore[return-value]


def normalize_text(text: str) -> str:
    """清理用户输入文本：转字符串并去首尾空白。"""
    normalized = str(text or "").strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="text 不能为空")
    return normalized


def trim_text(text: str, limit: int = 900) -> str:
    """将模型输出控制在安全长度内（仅用于 sum 分块中间结果）。"""
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "\n……（已截断）"


def split_reply(text: str) -> List[str]:
    """
    将模型回复按空行拆分为多条消息段落，适合在 QQ 群中逐条发送。

    规则：
    1. 只有空行才会触发分条，分条节奏由模型控制。
    2. 兜底：如果某段超过 MAX_SEGMENT_LEN，按单换行做二次分割，
       防止模型偶尔不遵守 prompt 导致超长单条消息。
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return [""]

    segments = [seg.strip() for seg in re.split(r"\n\s*\n", cleaned) if seg.strip()]
    if not segments:
        return [cleaned]

    # 兜底：超长段按单换行再拆
    MAX_SEGMENT_LEN = 500
    final: List[str] = []
    for seg in segments:
        if len(seg) <= MAX_SEGMENT_LEN:
            final.append(seg)
            continue
        buf = ""
        for line in seg.split("\n"):
            if not buf:
                buf = line
            elif len(buf) + len(line) + 1 <= MAX_SEGMENT_LEN:
                buf += "\n" + line
            else:
                final.append(buf)
                buf = line
        if buf:
            final.append(buf)

    # 过滤掉模型误输出的字面"空一行"/"空行"
    final = [seg for seg in final if not re.fullmatch(r"空一?行", seg.strip())]

    return final if final else [cleaned]


def split_text(text: str, chunk_size: int = SUMMARY_CHUNK_SIZE) -> List[str]:
    """
    将长文本切成多个块，供 .sum 模式逐块总结。
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    current = ""

    for paragraph in cleaned.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        if len(current) + len(paragraph) + 1 <= chunk_size:
            current += ("\n" if current else "") + paragraph
            continue

        if current:
            chunks.append(current)
            current = ""

        if len(paragraph) <= chunk_size:
            current = paragraph
            continue

        for start in range(0, len(paragraph), chunk_size):
            chunks.append(paragraph[start : start + chunk_size])

    if current:
        chunks.append(current)

    return chunks


def normalize_lookup_text(text: str) -> str:
    """
    将文本整理为适合做本地字符串匹配的形式：小写、去空白、只保留中文/英文/数字。
    """
    lowered = str(text or "").lower()
    lowered = re.sub(r"\s+", "", lowered)
    lowered = re.sub(r"[^\u4e00-\u9fffa-z0-9]", "", lowered)
    return lowered


def extract_chinese_term(text: str) -> str:
    """
    从词条 key 中提取纯中文部分。
    例如 "大失败(Fumble)" → "大失败"，"闪避" → "闪避"
    """
    cn_chars = re.findall(r"[\u4e00-\u9fff]+", str(text or ""))
    return "".join(cn_chars)


def simple_edit_distance(s1: str, s2: str) -> int:
    """
    标准 Levenshtein 编辑距离，纯 Python 实现。
    用于模糊匹配近似错字的术语。
    """
    if len(s1) < len(s2):
        return simple_edit_distance(s2, s1)
    if not s2:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            curr_row.append(min(
                curr_row[j] + 1,
                prev_row[j + 1] + 1,
                prev_row[j] + cost,
            ))
        prev_row = curr_row
    return prev_row[-1]


def extract_alias_target(value: str) -> str | None:
    """
    检测某个词条是否是"纯别名跳转"。

    例如：
    "{百分骰(Percentage, Percentage Dice)}"
    会被识别为一个指向目标词条的别名。
    """
    cleaned = str(value or "").strip()
    match = re.fullmatch(r"\{(.+?)}", cleaned)
    if not match:
        return None
    return match.group(1).strip() or None


# =========================================================
# 六、资料库加载与统一索引
# =========================================================

@lru_cache(maxsize=1)
def load_reference_sources() -> Dict[str, ReferenceSource]:
    """
    读取整个参考资料库目录中的 JSON 文件。

    返回值：
    - key: source_id，例如 rules / skills / magic
    - value: ReferenceSource

    如果某个文件不存在或格式异常，不会让整个系统崩溃，
    只是记录 warning，并跳过该来源。
    """
    loaded_sources: Dict[str, ReferenceSource] = {}

    for source_id, file_name in REFERENCE_SOURCE_FILES.items():
        file_path = os.path.join(REFERENCE_LIBRARY_DIR, file_name)

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, dict):
                logger.warning("Reference file is not an object: %s", file_path)
                continue

            helpdoc = data.get("helpdoc")
            if not isinstance(helpdoc, dict):
                logger.warning("Reference file missing helpdoc dict: %s", file_path)
                continue

            source_name = str(data.get("mod") or source_id)

            loaded_sources[source_id] = ReferenceSource(
                source_id=source_id,
                file_name=file_name,
                source_name=source_name,
                helpdoc={str(k): str(v) for k, v in helpdoc.items()},
            )

        except FileNotFoundError:
            logger.warning("Reference file not found: %s", file_path)
        except Exception as exc:
            logger.exception("Failed to load reference file %s: %s", file_path, exc)

    logger.info(
        "Loaded %s reference sources from %s",
        len(loaded_sources),
        REFERENCE_LIBRARY_DIR,
    )
    return loaded_sources


@lru_cache(maxsize=1)
def build_reference_entries() -> List[ReferenceEntry]:
    """
    将所有资料源中的 helpdoc 扁平化为统一的词条列表。
    """
    entries: List[ReferenceEntry] = []

    for source in load_reference_sources().values():
        for raw_key, raw_value in source.helpdoc.items():
            entry_text = str(raw_value)
            entries.append(
                ReferenceEntry(
                    source_id=source.source_id,
                    source_name=source.source_name,
                    raw_key=str(raw_key),
                    normalized_key=normalize_lookup_text(raw_key),
                    entry_text=entry_text,
                    alias_target=extract_alias_target(entry_text),
                )
            )

    logger.info("Built %s reference entries", len(entries))
    return entries


@lru_cache(maxsize=1)
def build_reference_entry_map() -> Dict[str, ReferenceEntry]:
    """
    构造按 "source_id::normalized_key" 索引的词条字典。

    这样后续做别名跟随时，可以先在同源中快速寻找目标词条。
    """
    mapping: Dict[str, ReferenceEntry] = {}
    for entry in build_reference_entries():
        mapping[f"{entry.source_id}::{entry.normalized_key}"] = entry
    return mapping


@lru_cache(maxsize=1)
def build_global_reference_key_map() -> Dict[str, List[ReferenceEntry]]:
    """
    构造按 normalized_key 聚合的全局词条索引。

    作用：
    - 当别名在"同源中找不到目标词条"时，可以退回全局搜索。
    - 同一规范化键可能对应多个来源，因此值是列表。
    """
    mapping: Dict[str, List[ReferenceEntry]] = {}
    for entry in build_reference_entries():
        mapping.setdefault(entry.normalized_key, []).append(entry)
    return mapping


def resolve_reference_entry(entry: ReferenceEntry, max_depth: int = 5) -> tuple[ReferenceEntry, List[str]]:
    """
    解析别名跳转，返回最终的"正文词条"。

    解析顺序：
    1. 如果不是别名，直接返回自身。
    2. 先在同一个 source 中查找别名目标。
    3. 同源找不到时，再退到全局查找。
    4. 为避免死循环，限制最大跳转深度并记录 visited。

    返回值：
    - 最终解析到的词条
    - alias_chain：别名链路，便于后面调试或解释
    """
    current = entry
    alias_chain: List[str] = []
    visited: set[str] = set()

    for _ in range(max_depth):
        if not current.alias_target:
            return current, alias_chain

        identity = f"{current.source_id}::{current.normalized_key}"
        if identity in visited:
            break
        visited.add(identity)

        alias_chain.append(current.raw_key)

        target_key = normalize_lookup_text(current.alias_target)
        same_source_match = build_reference_entry_map().get(f"{current.source_id}::{target_key}")
        if same_source_match:
            current = same_source_match
            continue

        global_matches = build_global_reference_key_map().get(target_key, [])
        if global_matches:
            current = global_matches[0]
            continue

        break

    return current, alias_chain


# =========================================================
# 七、字典查找索引与 LLM 路由
# =========================================================

@lru_cache(maxsize=1)
def build_term_to_entries_index() -> Dict[str, List[ReferenceEntry]]:
    """
    构建 term → entries 的查找索引。

    对每个词条 key，同时索引：
    - 完整的 normalized_key（如 "大失败fumble"）
    - 纯中文部分（如 "大失败"）

    这样 LLM 提取的标准术语可以直接命中。
    """
    index: Dict[str, List[ReferenceEntry]] = {}
    for entry in build_reference_entries():
        # 完整 normalized key
        if entry.normalized_key:
            index.setdefault(entry.normalized_key, []).append(entry)

        # 纯中文部分
        cn_term = extract_chinese_term(entry.raw_key)
        if cn_term and cn_term != entry.normalized_key:
            cn_norm = normalize_lookup_text(cn_term)
            if cn_norm:
                index.setdefault(cn_norm, []).append(entry)

    logger.info("Built term-to-entries index with %s terms", len(index))
    return index


def _add_candidate_hit(
    deduped_hits: Dict[str, RetrievedReferenceEntry],
    entry: ReferenceEntry,
    score: int,
) -> None:
    """将一个候选词条解析别名后加入去重结果集。"""
    resolved_entry, alias_chain = resolve_reference_entry(entry)
    canonical_key = f"{resolved_entry.source_id}::{resolved_entry.normalized_key}"

    hit: RetrievedReferenceEntry = {
        "score": score,
        "source_id": resolved_entry.source_id,
        "source_name": resolved_entry.source_name,
        "entry_key": resolved_entry.raw_key,
        "entry_text": resolved_entry.entry_text,
        "matched_key": entry.raw_key,
        "alias_chain": alias_chain,
    }

    existing = deduped_hits.get(canonical_key)
    if not existing or hit["score"] > existing["score"]:
        deduped_hits[canonical_key] = hit


def lookup_reference_entries(keywords: List[str], top_k: int = REFERENCE_TOP_K) -> List[RetrievedReferenceEntry]:
    """
    用 LLM 路由提取的关键词查找词条，四层匹配逐级兜底：

    1. key 精确匹配（得分 100）
    2. key 子串匹配（得分 40/30）
    3. key 模糊匹配 — edit distance（得分 18-30，仅在 1-2 未命中时触发）
    4. 正文搜索（得分 10，仅在 1-3 全未命中时触发）
    """
    term_index = build_term_to_entries_index()
    if not term_index or not keywords:
        return []

    deduped_hits: Dict[str, RetrievedReferenceEntry] = {}

    for keyword in keywords:
        kw_norm = normalize_lookup_text(keyword)
        if not kw_norm or len(kw_norm) < 1:
            continue

        key_matched = False

        # —— 第 1 层：精确匹配 ——
        exact_hits = term_index.get(kw_norm, [])
        for entry in exact_hits:
            _add_candidate_hit(deduped_hits, entry, 100)
            key_matched = True

        # —— 第 2 层：子串匹配 ——
        for term, entries in term_index.items():
            if term == kw_norm:
                continue
            if kw_norm in term:
                for entry in entries:
                    _add_candidate_hit(deduped_hits, entry, 40)
                    key_matched = True
            elif term in kw_norm:
                for entry in entries:
                    _add_candidate_hit(deduped_hits, entry, 30)
                    key_matched = True

        # —— 第 3 层：模糊匹配（仅在 1-2 层未命中时） ——
        if not key_matched and len(kw_norm) >= 2:
            for term, entries in term_index.items():
                if abs(len(term) - len(kw_norm)) > 2:
                    continue
                max_len = max(len(term), len(kw_norm))
                dist = simple_edit_distance(kw_norm, term)
                similarity = 1 - dist / max_len
                if similarity >= 0.6:
                    score = int(similarity * 30)
                    for entry in entries:
                        _add_candidate_hit(deduped_hits, entry, score)
                        key_matched = True

        # —— 第 4 层：正文搜索兜底（仅在所有 key 匹配都未命中时） ——
        if not key_matched and len(kw_norm) >= 2:
            for entry in build_reference_entries():
                if kw_norm in entry.entry_text.lower():
                    _add_candidate_hit(deduped_hits, entry, 10)

    ranked_hits = sorted(
        deduped_hits.values(),
        key=lambda h: h["score"],
        reverse=True,
    )
    logger.info(
        "lookup_reference_entries keywords=%s → %s hits (top: %s)",
        keywords,
        len(ranked_hits),
        [(h["entry_key"], h["score"]) for h in ranked_hits[:3]],
    )
    return ranked_hits[:top_k]


# 注入路由 prompt 的术语来源及其显示标签。
# 只包含"用户口语与规则书用词差异大"的来源（技能、术语、规则）。
# 怪物/魔法/典籍是专有名词，由模糊匹配处理更合适，不注入 prompt。
# 如果未来新增参考源需要注入，在此处添加 source_id → 标签映射即可。
ROUTER_HINT_SOURCES: Dict[str, str] = {
    "skills": "技能",
    "glossary": "术语",
    "rules": "规则",
}

# 术语提示注入 prompt 的最大字符数。超过此阈值时仅保留高频/短术语。
ROUTER_HINT_MAX_CHARS = 3000


@lru_cache(maxsize=1)
def build_router_term_hints() -> str:
    """
    从参考库提取术语列表，供路由 LLM 选词时参考。

    扩展性说明：
    - 当前只注入 skills/glossary/rules（~333 术语，~1900 字符），足够放入 prompt。
    - 如需纳入更多来源，在 ROUTER_HINT_SOURCES 中添加即可。
    - 当总字符数超过 ROUTER_HINT_MAX_CHARS 时，自动按术语长度截断（短术语优先保留，
      因为短术语更容易被用户以不同方式表述，长专有名词反而更适合模糊匹配）。
    """
    sources = load_reference_sources()
    categorized: Dict[str, set[str]] = {}

    for sid, label in ROUTER_HINT_SOURCES.items():
        src = sources.get(sid)
        if not src:
            continue
        terms: set[str] = set()
        for k in src.helpdoc.keys():
            cn = extract_chinese_term(k)
            if cn and len(cn) >= 2:
                terms.add(cn)
        if terms:
            categorized[sid] = terms

    # 组装并检查长度
    lines: List[str] = []
    total_terms = 0
    for sid, terms in categorized.items():
        sorted_terms = sorted(terms)
        total_terms += len(sorted_terms)
        lines.append(f"{ROUTER_HINT_SOURCES[sid]}：{', '.join(sorted_terms)}")

    result = "\n".join(lines)

    # 如果超过阈值，按术语长度优先保留短术语
    if len(result) > ROUTER_HINT_MAX_CHARS:
        all_terms = []
        for sid, terms in categorized.items():
            for t in terms:
                all_terms.append((sid, t))
        all_terms.sort(key=lambda x: len(x[1]))

        trimmed: Dict[str, list[str]] = {sid: [] for sid in categorized}
        char_count = 0
        for sid, t in all_terms:
            char_count += len(t) + 2  # 逗号和空格
            if char_count > ROUTER_HINT_MAX_CHARS:
                break
            trimmed[sid].append(t)

        lines = []
        total_terms = 0
        for sid in categorized:
            if trimmed[sid]:
                total_terms += len(trimmed[sid])
                lines.append(f"{ROUTER_HINT_SOURCES[sid]}：{', '.join(sorted(trimmed[sid]))}")
        result = "\n".join(lines)
        logger.warning("Router term hints truncated to %s chars (%s terms)", len(result), total_terms)

    logger.info("Built router term hints: %s terms, %s chars", total_terms, len(result))
    return result


ROUTER_PROMPT = """你是 CoC 7版跑团助手的输入分析器。分析用户的问题，返回 JSON。

分类规则：
- "rule": 在问 CoC 规则、技能、术语、怪物、法术、职业、典籍等规则书中可查的内容
- "general": 在问泛跑团问题（KP建议、情境处理、角色扮演建议等），或问助手自身（如"你是谁"）
- "irrelevant": 与 CoC 跑团完全无关（如"今天吃什么"）

如果是 "rule"：提取 1-5 个检索关键词。
- 如果用户的说法能在下面的术语列表中找到对应标准术语，使用标准术语作关键词，并在 user_terms 中记录映射
- 如果用户提到了具体名词（怪物名、法术名、典籍名等）但不在术语列表中，直接保留用户原话作为关键词。资料库中收录了大量怪物、法术和典籍词条，用原名就能查到。即使关键词只有一两个字（如怪物名"猫"），也要保留，不要因为太短就丢弃
- 绝对不要把具体名称替换成"怪物""法术""克苏鲁神话"等泛类别词
- 如果一个问题可能涉及多个相关技能或规则，把它们都列出来，让检索更全面

以下是资料库中实际存在的部分术语（仅技能/术语/规则类），提取关键词时请尽量从中选择：
{term_hints}

只输出 JSON，不要输出任何其他内容。

示例：
用户：躲避攻击怎么算
{{"type":"rule","keywords":["闪避"],"user_terms":{{"闪避":"躲避"}}}}

用户：SAN check失败会怎样
{{"type":"rule","keywords":["理智检定","疯狂发作"],"user_terms":{{"理智检定":"SAN check"}}}}

用户：我想撬开保险箱，要用什么技能
{{"type":"rule","keywords":["锁匠"],"user_terms":{{"锁匠":"撬开保险箱"}}}}

用户：贿赂他人使用什么技能
{{"type":"rule","keywords":["信用评级","说服","话术"],"user_terms":{{}}}}

用户：星之彩是什么
{{"type":"rule","keywords":["星之彩"],"user_terms":{{}}}}

用户：尤格索托斯是谁
{{"type":"rule","keywords":["尤格索托斯"],"user_terms":{{}}}}

用户：送神术要消耗多少魔法值
{{"type":"rule","keywords":["送神术"],"user_terms":{{}}}}

用户：猫的属性是怎样的？
{{"type":"rule","keywords":["猫"],"user_terms":{{}}}}

用户：一名调查员最多可以应付几只猫的攻击？
{{"type":"rule","keywords":["猫","战斗","闪避"],"user_terms":{{}}}}

用户：克苏鲁的仆役是怎样的存在？
{{"type":"rule","keywords":["克苏鲁的仆役"],"user_terms":{{}}}}

用户：你是谁
{{"type":"general","keywords":[],"user_terms":{{}}}}

用户：调查员迷路了KP怎么处理
{{"type":"general","keywords":[],"user_terms":{{}}}}

用户：今天吃什么
{{"type":"irrelevant","keywords":[],"user_terms":{{}}}}

用户：{question}"""


def route_query(question: str) -> dict:
    """
    调用 LLM 分析用户问题，返回分类和关键词。
    返回格式：{"type": "rule"|"general"|"irrelevant", "keywords": [...], "user_terms": {...}}
    """
    term_hints = build_router_term_hints()
    prompt = ROUTER_PROMPT.format(question=question, term_hints=term_hints)

    # LLM 调用失败（含 429）直接上抛，由 /chat 统一处理
    raw = llm_generate(prompt, options=ROUTER_MODEL_OPTIONS)

    # 提取 JSON（LLM 可能包裹在 markdown code block 中）
    json_match = re.search(r"\{.*}", raw, re.DOTALL)
    if not json_match:
        logger.warning("route_query JSON parse failed for '%s': %s", question[:50], raw[:200])
        return {"type": "general", "keywords": [], "user_terms": {}}

    result = json.loads(json_match.group())
    result.setdefault("type", "general")
    result.setdefault("keywords", [])
    result.setdefault("user_terms", {})

    # 校验 type 值
    if result["type"] not in {"rule", "general", "irrelevant"}:
        result["type"] = "general"

    logger.info("route_query(%s) → %s", question[:50], result)
    return result


def build_reference_context(hits: List[RetrievedReferenceEntry]) -> str:
    """将检索到的词条拼成 prompt 中可直接引用的规则上下文。"""
    refs: List[str] = []

    for index, hit in enumerate(hits, start=1):
        matched_note = ""
        if hit["matched_key"] != hit["entry_key"]:
            matched_note = f" | 命中词条：{hit['matched_key']}"

        refs.append(
            f"[规则内容{index} | 来源：{hit['source_name']} | 词条：{hit['entry_key']}{matched_note}]\n"
            f"{hit['entry_text'][:REFERENCE_ENTRY_SNIPPET_LIMIT]}"
        )

    return "\n\n".join(refs)



# =========================================================
# 八、Prompt 构造函数
# =========================================================

def build_generation_prompt(mode: ChatMode, text: str) -> str:
    """
    构造 npc / scene / sum / ask（兜底）等模式的基础 prompt。
    """
    if mode == "npc":
        return f"""请生成一个可直接用于 CoC 跑团的 NPC。

严格按以下格式输出，字段名不要改：
【姓名】
【身份】
【外貌】
【性格】
【隐藏信息】
【一句台词】

要求：
1. 必须完全使用上面的字段名，不要写成"名字"等别的说法
2. 控制在 400 字以内
3. 风格贴近 CoC 跑团，可直接被 KP 使用
4. 不要额外添加前言、后记或解释

需求：
{text}
"""

    if mode == "scene":
        return f"""请生成适合 KP 直接朗读的场景描写。

要求：
1. 贴近 CoC 氛围
2. 氛围感强，但不堆砌辞藻
3. 默认第一眼不直接揭示真相
4. 控制在 250 字以内
5. 不要写标题，不要额外解释

需求：
{text}
"""

    if mode == "sum":
        return f"""请把下面内容总结成适合跑团复盘的格式。

严格按以下格式输出：
【关键事件】
【关键人物】
【当前悬念】

要求：
1. 简洁清楚
2. 优先提炼对后续推进有用的信息
3. 不要添加额外标题或解释

内容：
{text}
"""

    return f"""请回答下面这个 CoC 或跑团相关问题。

要求：
1. 泛跑团问答、KP建议、情境判断都行
2. 如果不确定，用自己的话表达不确定，不要用固定模板句
3. 不要混入其他TRPG系统规则
4. 不要使用【】等格式标记，直接说就行
5. 需要分条发送的内容之间用一个空白行隔开（连续两个换行符）；没有空白行的内容会合并为同一条消息
6. 不要每句话都分段，只在话题切换、补充说明或回答层次明显变化时才分段。绝对不要输出"空一行"这几个字。尽量控制在 3-4段以内，最多不超过5段。

问题：
{text}
"""


def build_rule_prompt(question: str, refs_text: str, *, term_hints: str = "") -> str:
    """
    构造规则回答 prompt（用户侧内容）。
    system role 由调用方单独传入 RULE_SYSTEM_PROMPT。
    """
    hint_line = f"\n\n补充说明：{term_hints}" if term_hints else ""

    return f"""下面是从规则书中检索到的相关内容，请依据这些内容回答用户的问题：

{refs_text}

用户问题：
{question}{hint_line}

回答要求：
1. 直接回答用户的问题，语气自然，像在群里聊天
2. 严格依据规则书内容回答，绝对不要编造规则数值
3. 如果用户用词不精确但检索到了相关词条，直接提供该词条的完整内容，不要纠结用户的用词错误
4. 如果检索到的内容包含怪物或生物的属性数据，必须同时展示掷骰公式和均值（如"STR 1D3×5, 均值10"），不要只写均值
5. 如果涉及数值判断（成功/失败/大成功/大失败等），先确认规则书中的具体判定条件和数值，再给出明确结论，不要边推理边改口
6. 如果检索到的内容同时包含标准/默认规则和可选/变体规则，先说标准/默认规则怎么处理，再说可选规则作为补充，不要混在一起说
7. 如果规则书内容不足以回答，用自己的话告诉用户这个问题你不太有把握，可能需要KP来裁定
8. 不要罗列你引用了哪些词条，用户不需要知道后台细节
9. 不要使用【】标记分段，不要写成填表式回答
10. 简洁明了，适合直接发QQ群
11. 需要分条发送的内容之间用一个空白行隔开（连续两个换行符）；没有空白行的内容会合并为同一条消息
12. 不要每句话都分段，相关内容放在同一段里，只在话题切换或补充说明时才分段。绝对不要输出"空一行"这几个字。尽量控制在 3-4段以内，最多不超过5段。
"""



def build_partial_summary_prompt(index: int, total: int, chunk: str) -> str:
    """
    构造 .sum 模式在"分块总结阶段"的 prompt。
    system role 由调用方单独传入 SYSTEM_PROMPT。
    """
    return f"""下面是第 {index}/{total} 段跑团记录，请先做局部总结。
严格按以下格式输出：
【关键事件】
【关键人物】
【当前悬念】

要求：
1. 保留这一段里真正重要的信息
2. 不要扩写
3. 不要添加额外标题或解释

内容：
{chunk}
"""


def build_final_summary_prompt(merged_partials: str) -> str:
    """
    构造 .sum 模式在"最终整合阶段"的 prompt。
    system role 由调用方单独传入 SYSTEM_PROMPT。
    """
    return f"""下面是若干段跑团记录的局部总结，请整合成最终总结。
严格按以下格式输出：
【关键事件】
【关键人物】
【当前悬念】

要求：
1. 合并重复信息
2. 保留最重要线索
3. 简洁清楚
4. 不要添加额外标题或解释

内容：
{merged_partials}
"""


# =========================================================
# 九、LLM 调用
# =========================================================

def llm_generate(
    prompt: str,
    *,
    system_prompt: str | None = None,
    options: Dict | None = None,
) -> str:
    """
    调用 LLM 生成文本（OpenAI 兼容 API）。
    遇到 429 自动重试最多 3 次（指数退避），其他错误直接抛出。

    参数：
    - prompt: 用户侧 prompt 内容。
    - system_prompt: 可选的 system role 消息，用于指令遵循效果更好的角色分离。
    - options: 模型调用参数覆盖。
    """
    final_options = options or MODEL_OPTIONS

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    # 构建 API 调用参数
    create_kwargs: Dict = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": final_options.get("temperature", 0.65),
        "top_p": final_options.get("top_p", 0.92),
        "max_tokens": final_options.get("max_tokens", 2048),
    }
    # 如果 options 指定了 reasoning_effort，传给 API（用于关闭路由的推理过程）
    if "reasoning_effort" in final_options:
        create_kwargs["reasoning_effort"] = final_options["reasoning_effort"]

    for attempt in range(3):
        try:
            response = client.chat.completions.create(**create_kwargs)  # type: ignore[arg-type]
            raw = str(response.choices[0].message.content or "")
            # GLM/Qwen 的 <think>...</think> 思考标签，需要去除
            answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if not answer or len(answer) < 5:
                raise RuntimeError("模型返回为空")
            return answer
        except RateLimitError:
            if attempt < 2:
                wait = 2 ** attempt
                logger.warning("llm_generate 429, retry %d/2 after %ds", attempt + 1, wait)
                time.sleep(wait)
                continue
            raise

    # 理论上不可达（成功时 return，429 耗尽时 raise），但满足类型检查
    raise RuntimeError("LLM 调用失败")


# =========================================================
# 十、业务处理函数
# =========================================================

def build_term_hints(user_terms: Dict[str, str]) -> str:
    """
    当用户使用非标准术语时，生成提示文本。
    例：user_terms = {"闪避": "躲避"}
    → "用户提到的「躲避」对应规则术语「闪避」"
    """
    if not user_terms:
        return ""
    parts = []
    for standard_term, user_term in user_terms.items():
        parts.append(f"用户提到的「{user_term}」对应规则术语「{standard_term}」")
    return "；".join(parts)


def handle_ask(question: str, force_rule: bool = False) -> str:
    """
    统一问答入口。

    force_rule=False: .ask，LLM 路由决定走哪个管线
    force_rule=True:  .askrule，强制走规则管线（查不到就明确告知，不降级）
    """
    # 1. LLM 路由
    route = route_query(question)
    query_type = route["type"]
    keywords = route.get("keywords", [])
    user_terms = route.get("user_terms", {})

    if force_rule:
        query_type = "rule"
        # askrule 兜底：router 没提取出关键词时，直接用用户原文作为关键词
        if not keywords:
            keywords = [question]
            logger.info("handle_ask(force_rule): router gave no keywords, using raw input")

    # 2. irrelevant 判定（askrule 跳过）
    if query_type == "irrelevant" and not force_rule:
        return "这个问题好像和 CoC 跑团没什么关系，我只能帮你处理跑团相关的问题哦。"

    # 3. 规则查询
    if query_type == "rule" and keywords:
        hits = lookup_reference_entries(keywords, top_k=REFERENCE_TOP_K)
        if hits:
            refs_text = build_reference_context(hits)
            term_hints = build_term_hints(user_terms)
            prompt = build_rule_prompt(question, refs_text, term_hints=term_hints)
            return llm_generate(prompt, system_prompt=RULE_SYSTEM_PROMPT, options=RULE_MODEL_OPTIONS)

        # askrule 查不到时明确告知，不降级到泛问答
        if force_rule:
            return "没有在规则库里找到相关内容，可能需要翻一下规则书原文，或者换个关键词试试 .askrule。"

    if query_type == "rule":
        logger.warning("handle_ask: rule query but no keywords/hits, falling back — q=%s", question[:80])

    # 4. 泛问答（只有 .ask 会走到这里）
    prompt = build_generation_prompt("ask", question)
    return llm_generate(prompt, system_prompt=SYSTEM_PROMPT, options=ASK_MODEL_OPTIONS)


def handle_sum(text: str) -> str:
    """
    处理 .sum 长文本总结。
    """
    chunks = split_text(text, chunk_size=SUMMARY_CHUNK_SIZE)
    if not chunks:
        raise RuntimeError("待总结文本为空")

    if len(chunks) == 1:
        prompt = build_generation_prompt("sum", chunks[0])
        return llm_generate(prompt, system_prompt=SYSTEM_PROMPT)

    partials: List[str] = []
    total = len(chunks)

    for index, chunk in enumerate(chunks, start=1):
        partials.append(
            trim_text(llm_generate(build_partial_summary_prompt(index, total, chunk), system_prompt=SYSTEM_PROMPT))
        )

    merged = "\n\n".join(partials)
    final_answer = llm_generate(build_final_summary_prompt(merged), system_prompt=SYSTEM_PROMPT)
    return final_answer


def handle_generation(mode: ChatMode, text: str) -> str:
    """
    处理 npc / scene 等普通生成模式。

    这些模式当前不默认检索参考资料库，
    以避免输出被"资料说明腔"污染。
    """
    prompt = build_generation_prompt(mode, text)
    return llm_generate(prompt, system_prompt=SYSTEM_PROMPT)


def dispatch_chat(mode: ChatMode, text: str) -> str:
    """
    统一的业务分发入口。
    """
    if mode == "ask":
        return handle_ask(text, force_rule=False)
    if mode == "askrule":
        return handle_ask(text, force_rule=True)
    if mode == "sum":
        return handle_sum(text)
    return handle_generation(mode, text)


# =========================================================
# 十一、接口
# =========================================================

@app.get("/health")
def health() -> Dict[str, object]:
    """
    健康检查接口。

    返回：
    - 当前模型名
    - 已加载资料源数量
    - 已构建词条数量
    """
    sources = load_reference_sources()
    entries = build_reference_entries()
    return {
        "ok": True,
        "model": MODEL_NAME,
        "reference_sources_loaded": len(sources),
        "reference_entries_loaded": len(entries),
    }


@app.post("/chat")
def chat(req: ChatRequest) -> Dict[str, object]:
    """
    主聊天接口。返回格式：{"ok": true, "reply": ["段落1", "段落2", ...]}
    """
    try:
        mode = normalize_mode(req.mode)
        text = normalize_text(req.text)

        logger.info("/chat mode=%s len=%s", mode, len(text))

        answer = dispatch_chat(mode, text)
        segments = split_reply(answer)

        logger.info("/chat done mode=%s segments=%s preview=%s", mode, len(segments), segments[0][:80])
        return {"ok": True, "reply": segments}

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=f"模型调用失败：{exc}") from exc
