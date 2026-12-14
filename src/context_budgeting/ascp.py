"""ASCP for frozen article pools. Only retrieval and KB fields enter selection.

ASCP cho tập Điều luật cố định (frozen article pools). Chỉ dùng các trường từ retrieval và KB để chọn lọc.
"""
import re
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from src.context_budgeting.config import FIXED, Policy
from src.context_budgeting.formatter import count_chat_tokens, count_text_tokens, render_context_blocks
from src.context_budgeting.legal_cues import (
    CONDITION_RE, EXCEPTION_QUERY_RE, OBLIGATION_CHUNK_RE, PENALTY_CHUNK_RE,
    PENALTY_QUERY_RE, has_substantive_exception,
)
from src.context_budgeting.schemas import article_key
from src.kb.schemas import KBChunk
from src.legal_common import build_user_prompt
from src.retrieval.schemas import RetrievedArticle


def adaptive_k(scores: Sequence[float]) -> int:
    """Largest gap on ranked article scores. Avoid splitting a flat ranking."""
    if len(scores) < 2 or scores[0] == scores[-1]:
        return len(scores)
    return max(range(1, len(scores)), key=lambda i: scores[i-1] - scores[i])


def roles(text: str, *, query: bool = False) -> set[str]:
    checks = {
        "penalty": (PENALTY_QUERY_RE if query else PENALTY_CHUNK_RE).search(text),
        "obligation": OBLIGATION_CHUNK_RE.search(text),
        "condition": CONDITION_RE.search(text),
        "exception": EXCEPTION_QUERY_RE.search(text) if query else has_substantive_exception(text),
    }
    return {key for key, match in checks.items() if match}

# Tìm dẫn chiếu đến Khoản hoặc Điểm trong câu ngoại lệ.
REF = re.compile(
    r"\b(?:trừ|ngoại trừ)(?: trường hợp| (?:các )?hành vi(?: vi phạm)?)?(?: quy định)?(?: tại)?:?"
    r"(?: điểm ([a-zđ]))? khoản (\d+)\b(?: điều (\d+[a-z]?|này))?", re.I
)


ReferenceKey = tuple[str, str, int, str]
Bundle = tuple[frozenset[str], set[str]]
_REF_LIST = re.compile(r"\s*(?:[,;]|và|hoặc)\s*(?:điểm|khoản)\b", re.I)
_REF_DOC = re.compile(r"\s+(?:của\s+)?(?:luật|nghị định|thông tư|bộ luật)\b", re.I)


def dependencies(
    kb: dict[str, KBChunk],
    node: str,
    policy: Policy,
    index: dict[ReferenceKey, list[str]],
    children: dict[str, list[str]] | None = None,
) -> Bundle:
    """Lấy trọn chuỗi cha và ngoại lệ. Dẫn chiếu mơ hồ không được tự chọn đích."""
    todo, seen, unresolved = [node], set(), set()
    while todo:
        cid = todo.pop()
        if cid in seen:
            continue
        seen.add(cid)
        c = kb[cid]
        if policy.parent and c.parent_id:
            if c.parent_id in kb:
                todo.append(c.parent_id)
            else:
                unresolved.add(c.parent_id)
        if not policy.protect:
            continue
        for m in REF.finditer(c.text):
            point, clause, article = m.groups()
            tail = c.text[m.end():]
            if _REF_LIST.match(tail):
                # Chưa xác định được phạm vi của cả danh sách. Giữ cờ review.
                continue
            if _REF_DOC.match(tail) and not re.match(
                r"\s+(?:của\s+)?(?:luật|nghị định|thông tư|bộ luật)\s+này\b", tail, re.I
            ):
                unresolved.add(m.group())
                continue
            if not article or article.lower() == "này":
                article = c.article_id
            key = (article_key(c)[0], article.lower(), int(clause), (point or "").lower())
            targets = index.get(key, [])
            if len(targets) != 1:
                unresolved.add(f"ambiguous_reference: {m.group()}" if targets else m.group())
                continue
            target = targets[0]
            todo.append(target)
            if not point:
                # Câu dẫn của Khoản không chứa nội dung các Điểm liệt kê bên dưới.
                if children is None:
                    todo.extend(i for i, chunk in kb.items() if chunk.parent_id == target)
                else:
                    todo.extend(children.get(target, ()))
    return frozenset(seen), unresolved


class ArticlePool:
    """Chia sẻ cache giữa các policy trên cùng một câu hỏi."""

    def __init__(self, query: str, articles: Sequence[RetrievedArticle],
                 kb: dict[str, KBChunk], tokenizer: Any, cap: int = 4096):
        self.query, self.kb, self.cap = query, kb, cap
        self.articles = sorted(articles, key=lambda a: -a.score)
        self.scores = {c.chunk_id: c.score for a in articles for c in a.evidence_chunks}
        self.labels = {cid: roles(c.text) for cid, c in kb.items()}
        self.index: dict[ReferenceKey, list[str]] = defaultdict(list)
        self.children: dict[str, list[str]] = defaultdict(list)
        for cid, c in kb.items():
            if c.clause_no is not None:
                self.index[(*article_key(c), c.clause_no, (c.point_label or "").lower())].append(cid)
            if c.parent_id:
                self.children[c.parent_id].append(cid)

        @lru_cache(maxsize=512)
        def render(ids: frozenset[str], group: bool) -> tuple[str, int]:
            order = sorted(ids, key=lambda i: (-self.scores.get(i, 0), kb[i].order, i))
            text, _ = render_context_blocks([kb[i] for i in order], hierarchy_grouping=group,
                                            score_map=self.scores, include_articles=False)
            return build_user_prompt(query, text), count_text_tokens(text, tokenizer=tokenizer)

        @lru_cache(maxsize=256)
        def fits(prompt: str) -> bool:
            return count_chat_tokens(prompt, tokenizer=tokenizer) <= cap

        self.render, self.fits = render, fits

    def _role_candidates(self, seeds: list[str], candidates: list[str], n: int,
                         missing: set[str], policy: Policy) -> list[list[str]]:
        """Ưu tiên retrieval, cùng Khoản, cùng Điều rồi mới mở rộng sang Điều khác."""
        scopes = {article_key(a) for a in self.articles[:n]}
        clauses = {(*article_key(self.kb[i]), self.kb[i].clause_no) for i in seeds}
        siblings, related = [], []
        for cid, c in self.kb.items():
            if cid in self.scores or article_key(c) not in scopes or not self.labels[cid] & missing:
                continue
            if not policy.parent and cid in self.children:
                continue
            if not policy.protect and self.labels[cid] & missing == {"exception"}:
                continue
            same_clause = c.clause_no is not None and (*article_key(c), c.clause_no) in clauses
            (siblings if same_clause else related).append(cid)
        lower = [c.chunk_id for a in self.articles[n:] for c in a.evidence_chunks]
        return [candidates, siblings, related, lower]

    def select(self, policy: Policy, *, fixed: int = FIXED) -> tuple[str, list[str], dict[str, Any]]:
        n = adaptive_k([a.score for a in self.articles]) if policy.adaptive_k else 2
        groups = [sorted(a.evidence_chunks, key=lambda c: -c.score) for a in self.articles[:n]]
        seeds = [g[0].chunk_id for g in groups if g]
        candidates = [c.chunk_id for g in groups for c in g]
        missing = roles(self.query, query=True) if policy.legal else set()
        chosen: frozenset[str] = frozenset()
        missing_refs: set[str] = set()
        rejected: set[frozenset[str]] = set()
        skipped: set[frozenset[str]] = set()
        bundles: dict[str, Bundle] = {}

        def bundle(i: str) -> Bundle:
            if i not in bundles:
                bundles[i] = dependencies(self.kb, i, policy, self.index, self.children)
            return bundles[i]

        def pack(i: str, *, required: bool = True) -> None:
            nonlocal chosen
            ids, refs = bundle(i)
            if refs:
                if required:
                    missing_refs.update(refs)
                return
            if ids <= chosen:
                return
            if ids not in rejected:
                prompt, cost = self.render(chosen | ids, policy.group)
                if cost > fixed or not self.fits(prompt):
                    rejected.add(ids)
            if ids in rejected:
                if required:
                    skipped.add(ids)
                return
            for cid in ids - chosen:
                missing.difference_update(self.labels[cid])
            chosen |= ids

        if seeds:
            pack(seeds[0])

        # Chỉ tính role đã có sau khi đóng gói thành công. Một nhóm bị loại
        # vẫn cho phép thử nhóm nhỏ hơn, kể cả chunk cha có trong retrieval.
        if missing:
            for tier in self._role_candidates(seeds, candidates, n, missing, policy):
                while missing:
                    options = []
                    for i in tier:
                        ids, refs = bundle(i)
                        if refs or ids <= chosen or ids in rejected:
                            continue
                        gain = len(missing & set().union(*(self.labels[j] for j in ids)))
                        if gain:
                            options.append((gain, self.scores.get(i, 0), -self.render(chosen | ids, policy.group)[1], i))
                    if not options:
                        break
                    pack(max(options)[-1], required=False)
                if not missing:
                    break

        for chunk in groups[0] if groups else []:
            pack(chunk.chunk_id)
        if missing or re.search(r"\b(?:và|hoặc|những|các|gồm)\b|[;?].+\w", self.query, re.I):
            for i in seeds[1:]:
                pack(i)
        for i in candidates:
            pack(i, required=False)

        prompt, _ = self.render(chosen, policy.group)
        if not self.fits(prompt):
            raise ValueError("Empty prompt exceeds input limit")
        review = sorted(
            i for i in chosen if policy.protect and re.search(
                r"\btrừ\b[^.]*?(?:điểm|khoản)[^.]*?(?:[,;]|\bvà\b|\bhoặc\b)\s*(?:điểm|khoản)",
                self.kb[i].text, re.I)
        )
        return prompt, sorted(chosen), dict(
            k=len(groups), budget=fixed, skipped=len(skipped),
            review=review, unresolved=sorted(missing_refs), missing_roles=sorted(missing),
            insufficient=not chosen or bool(review or missing_refs or missing or skipped),
        )
