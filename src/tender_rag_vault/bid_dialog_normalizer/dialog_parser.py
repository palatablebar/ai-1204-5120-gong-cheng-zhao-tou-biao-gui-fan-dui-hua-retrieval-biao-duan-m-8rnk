"""M1 核心解析引擎：原文字符级 Offset 映射、标段/清单抽取与多轮指代补全。"""

from __future__ import annotations

import re
import unicodedata

from .contracts import ClauseSegment, DialogTurn, NormalizedTextMapping, ResolvedBidQuery

ZERO_WIDTH_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u00ad"})
LOT_CODE_PATTERN = re.compile(r"(?<![A-Za-z0-9])LOT[-_ ]?([A-Z0-9]{1,6})(?![A-Za-z0-9])", re.IGNORECASE)
CN_LOT_PATTERN = re.compile(r"(?<![A-Za-z0-9])([A-Z0-9]{1,4})\s*标段|标段\s*([A-Z0-9]{1,4})(?![A-Za-z0-9])", re.IGNORECASE)
BOQ_CODE_PATTERN = re.compile(r"(?<!\d)(\d{9,12})(?!\d)")
# 父级清单编码（章/节层级，6-8 位）仅在"清单/清单项/编码"上下文后采信，避免误抓普通数字
BOQ_PARENT_PATTERN = re.compile(r"(?:清单(?:项|目)?|编码)\s*[:：]?\s*(\d{6,8})(?!\d)")
SENTENCE_BOUNDARY_RE = re.compile(r"[。；;！？!\n]+")
ASCII_WORD_RE = re.compile(r"[a-z0-9][a-z0-9._%-]*")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

LOT_PRONOUNS = ("该标段", "前述标段", "上述标段", "这个标段", "此标段", "本标段")
BOQ_PRONOUNS = ("该清单", "前述清单", "这个清单项", "该清单项", "上述清单", "此清单")
TOPIC_PRONOUNS = ("这个比例", "该比例", "前述规定", "最新规定", "上述系数", "这个条款")
# 明确转向标记：出现这些措辞表示造价师主动切换议题/清单，历史编码不得再划范围
TOPIC_SHIFT_MARKERS = (
    "另外",
    "再问",
    "换个",
    "另一",
    "别的",
    "转向",
    "改问",
    "顺便问",
    "还有一个问题",
    "下一个问题",
    "至于",
    "那么关于",
)

ENGINEERING_TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("主材价差调整", ("调差", "价差", "主材", "波动", "信息价", "钢筋", "混凝土")),
    ("履约担保", ("保函", "担保", "履约", "保证金")),
    ("工程量偏差", ("工程量", "偏差", "漏项", "综合单价", "重新组价")),
    ("评标底价与控制价", ("底价", "标底", "控制价", "拦标价", "限价", "基准系数", "异常低价")),
    ("暂列金额", ("暂列金额", "预留金", "补充协议")),
    ("质保与涂装", ("质保", "质保金", "涂装", "防腐", "钢箱梁", "尾款")),
    ("施工便道补贴", ("便道", "补贴", "临时施工")),
)


def build_origin_mapping(raw_text: str) -> NormalizedTextMapping:
    """执行 NFKC + 去零宽 + CRLF/全角空白归一，并保留逐字符原文 [start, end) 映射。"""
    if not raw_text:
        return NormalizedTextMapping(raw_text="", normalized_text="", char_spans=())

    norm_chars: list[str] = []
    spans: list[tuple[int, int]] = []
    dropped_zw = 0
    collapsed_ws = 0

    idx = 0
    length = len(raw_text)
    pending_ws_start: int | None = None
    pending_ws_end: int = 0

    while idx < length:
        ch = raw_text[idx]
        if ch in ZERO_WIDTH_CHARS:
            dropped_zw += 1
            idx += 1
            continue

        if ch == "\r" and idx + 1 < length and raw_text[idx + 1] == "\n":
            step_end = idx + 2
            is_space = True
        else:
            step_end = idx + 1
            is_space = ch.isspace() or ch == "\u3000"

        if is_space:
            if pending_ws_start is None:
                pending_ws_start = idx
            else:
                collapsed_ws += 1
            pending_ws_end = step_end
            idx = step_end
            continue

        if pending_ws_start is not None:
            if norm_chars:
                norm_chars.append(" ")
                spans.append((pending_ws_start, pending_ws_end))
            else:
                collapsed_ws += 1
            pending_ws_start = None

        nfkc_piece = unicodedata.normalize("NFKC", ch)
        if not nfkc_piece:
            idx = step_end
            continue
        for mapped_ch in nfkc_piece:
            if mapped_ch.isspace():
                if norm_chars and norm_chars[-1] != " ":
                    norm_chars.append(" ")
                    spans.append((idx, step_end))
                else:
                    collapsed_ws += 1
            else:
                norm_chars.append(mapped_ch)
                spans.append((idx, step_end))
        idx = step_end

    if pending_ws_start is not None:
        collapsed_ws += 1

    return NormalizedTextMapping(
        raw_text=raw_text,
        normalized_text="".join(norm_chars),
        char_spans=tuple(spans),
        dropped_zero_width_count=dropped_zw,
        collapsed_whitespace_count=collapsed_ws,
    )


def extract_lot_codes(normalized_text: str) -> tuple[str, ...]:
    found: list[str] = []
    for match in LOT_CODE_PATTERN.finditer(normalized_text):
        code = f"LOT-{match.group(1).upper()}"
        if code not in found:
            found.append(code)
    for match in CN_LOT_PATTERN.finditer(normalized_text):
        token = (match.group(1) or match.group(2) or "").upper()
        if token and not token.startswith("LOT"):
            code = f"LOT-{token}"
            if code not in found:
                found.append(code)
    return tuple(found)


def extract_boq_codes(normalized_text: str) -> tuple[str, ...]:
    found: list[str] = []
    # 先抽取 9-12 位完整子目编码，再补抽"清单"上下文后的 6-8 位父级编码
    for match in BOQ_CODE_PATTERN.finditer(normalized_text):
        code = match.group(0)
        if code not in found:
            found.append(code)
    for match in BOQ_PARENT_PATTERN.finditer(normalized_text):
        code = match.group(1)
        if code not in found:
            found.append(code)
    return tuple(found)


def extract_topics(normalized_text: str) -> tuple[str, ...]:
    hits: list[str] = []
    for topic_name, keywords in ENGINEERING_TOPICS:
        if any(kw in normalized_text for kw in keywords):
            hits.append(topic_name)
    return tuple(hits)


def tokenize_engineering_text(normalized_text: str) -> tuple[str, ...]:
    """抽取适用于招投标规范检索的字母数字词元与中文双字切分。"""
    lowered = normalized_text.lower()
    tokens: list[str] = []
    for match in ASCII_WORD_RE.finditer(lowered):
        tok = match.group(0)
        if tok:
            tokens.append(tok)
    for match in CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for pos in range(len(run) - 1):
                tokens.append(run[pos : pos + 2])
            if len(run) >= 3:
                for pos in range(len(run) - 2):
                    tokens.append(run[pos : pos + 3])
    return tuple(tokens)


def segment_clause_with_offsets(raw_text: str) -> list[ClauseSegment]:
    """按条款句界切分，并将每个句段映射回原文字符级区间。"""
    mapping = build_origin_mapping(raw_text)
    norm_text = mapping.normalized_text
    if not norm_text:
        return []

    segments: list[ClauseSegment] = []
    cursor = 0
    for match in SENTENCE_BOUNDARY_RE.finditer(norm_text):
        seg_end = match.end()
        _append_segment(mapping, segments, cursor, seg_end)
        cursor = seg_end
    if cursor < len(norm_text):
        _append_segment(mapping, segments, cursor, len(norm_text))
    return segments


def _append_segment(
    mapping: NormalizedTextMapping,
    segments: list[ClauseSegment],
    raw_start: int,
    raw_end: int,
) -> None:
    norm = mapping.normalized_text
    left = raw_start
    right = raw_end
    while left < right and norm[left].isspace():
        left += 1
    while right > left and norm[right - 1].isspace():
        right -= 1
    if left >= right:
        return
    seg_norm = norm[left:right]
    orig_start, orig_end = mapping.map_range_to_raw(left, right)
    raw_excerpt = mapping.raw_text[orig_start:orig_end]
    segments.append(
        ClauseSegment(
            segment_index=len(segments),
            normalized_text=seg_norm,
            raw_excerpt=raw_excerpt,
            orig_start=orig_start,
            orig_end=orig_end,
            lot_codes=extract_lot_codes(seg_norm),
            boq_codes=extract_boq_codes(seg_norm),
        )
    )


def detect_topic_shift(normalized_text: str, current_topics: tuple[str, ...]) -> bool:
    """判断本轮追问是否明确转向别的议题/清单。

    两种信号满足其一即视为转向：
    1. 字面出现显式转向措辞（"另外问一下"、"换个清单"等）；
    2. 本轮自带可识别业务主题，且没有任何回指代词（说明在开启新议题而非承接旧编码）。
    """
    if any(marker in normalized_text for marker in TOPIC_SHIFT_MARKERS):
        return True
    has_back_reference = any(
        p in normalized_text
        for p in LOT_PRONOUNS + BOQ_PRONOUNS + TOPIC_PRONOUNS
    )
    return bool(current_topics) and not has_back_reference


def resolve_dialog_query(
    current_query: str,
    history: list[str] | tuple[str, ...] = (),
    explicit_lot_code: str | None = None,
) -> ResolvedBidQuery:
    """结合历史评标追问补全省略的标段、清单编码与业务主题。

    编码继承遵循"显式优先、回指才继承、转向即甩开"：
    - 本轮字面明写的编码进入 ``explicit_*``，是检索范围约束的唯一合法来源；
    - 仅当本轮出现回指代词且自身缺编码时，才从历史继承到 ``inherited_*``，
      继承编码只作弱相关信号，不参与硬筛；
    - 检测到明确转向且本轮未回指旧编码时，整体甩开历史编码，防止旧编码污染新议题召回。
    """
    current_mapping = build_origin_mapping(current_query)
    norm_current = current_mapping.normalized_text
    turns = tuple(
        DialogTurn(turn_index=i, utterance=build_origin_mapping(msg).normalized_text)
        for i, msg in enumerate(history)
        if msg and msg.strip()
    )

    # 本轮字面明写的编码：造价师本次意图的直接证据
    cur_lots = extract_lot_codes(norm_current)
    cur_boqs = extract_boq_codes(norm_current)
    cur_topics = extract_topics(norm_current)
    explicit_lot = cur_lots[0] if cur_lots else None
    explicit_boqs: list[str] = list(cur_boqs)

    topic_shift = detect_topic_shift(norm_current, cur_topics)
    has_lot_pronoun = any(p in norm_current for p in LOT_PRONOUNS)
    has_boq_pronoun = any(p in norm_current for p in BOQ_PRONOUNS)
    has_topic_pronoun = any(p in norm_current for p in TOPIC_PRONOUNS)

    # 只有真正用代词回指时才允许继承；明确转向时禁止把旧编码带进来
    inherited_lot: str | None = None
    inherited_boqs: list[str] = []
    inherited_topics: list[str] = []
    inherited_turn: int | None = None
    coref_applied = False

    allow_lot_inherit = explicit_lot is None and has_lot_pronoun and not topic_shift
    allow_boq_inherit = not explicit_boqs and (has_boq_pronoun or has_topic_pronoun) and not topic_shift
    allow_topic_inherit = not cur_topics and has_topic_pronoun and not topic_shift

    for turn in reversed(turns):
        if allow_lot_inherit and inherited_lot is None:
            hist_lots = extract_lot_codes(turn.utterance)
            if hist_lots:
                inherited_lot = hist_lots[0]
                inherited_turn = turn.turn_index
                coref_applied = True
        if allow_boq_inherit and not inherited_boqs:
            hist_boqs = extract_boq_codes(turn.utterance)
            if hist_boqs:
                inherited_boqs.extend(hist_boqs)
                if inherited_turn is None:
                    inherited_turn = turn.turn_index
                coref_applied = True
        if allow_topic_inherit and not inherited_topics:
            hist_topics = extract_topics(turn.utterance)
            if hist_topics:
                inherited_topics.extend(hist_topics)
                if inherited_turn is None:
                    inherited_turn = turn.turn_index
                coref_applied = True

    resolved_lot = explicit_lot or inherited_lot
    if resolved_lot is None and explicit_lot_code:
        # API/CLI 显式传入的 lot 同样视为本次请求明写的范围
        explicit_lot = explicit_lot_code.strip().upper()
        resolved_lot = explicit_lot

    resolved_boqs = list(dict.fromkeys(explicit_boqs + inherited_boqs))
    resolved_topics = list(dict.fromkeys(list(cur_topics) + inherited_topics))

    resolved_text = norm_current
    if norm_current:
        prefixes: list[str] = []
        if resolved_lot and resolved_lot not in norm_current.upper():
            prefixes.append(f"标段{resolved_lot}")
        for boq in resolved_boqs:
            if boq not in norm_current:
                prefixes.append(f"清单{boq}")
        for topic in resolved_topics:
            if topic not in norm_current and coref_applied:
                prefixes.append(topic)
        if prefixes:
            resolved_text = " ".join(prefixes) + " " + norm_current
            coref_applied = True

    tokens = tokenize_engineering_text(resolved_text) if resolved_text else ()
    return ResolvedBidQuery(
        raw_query=current_query,
        normalized_query=norm_current,
        resolved_query=resolved_text,
        detected_lot_code=resolved_lot,
        detected_boq_codes=tuple(dict.fromkeys(resolved_boqs)),
        detected_topics=tuple(dict.fromkeys(resolved_topics)),
        coreference_applied=coref_applied,
        inherited_from_turn=inherited_turn,
        query_tokens=tokens,
        mapping=current_mapping,
        history_turns=turns,
        explicit_lot_code=explicit_lot,
        explicit_boq_codes=tuple(dict.fromkeys(explicit_boqs)),
        inherited_lot_code=inherited_lot,
        inherited_boq_codes=tuple(dict.fromkeys(inherited_boqs)),
        topic_shift_detected=topic_shift,
    )
