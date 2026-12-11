"""Group-stratified Dev/Test splitting preserving exact counts and zero article overlap."""
from __future__ import annotations

import collections
import random
from dataclasses import dataclass

from src.evaluation.schemas import AnnotatedGoldenQAItem

StratumKey = tuple[str, bool, bool]


@dataclass(frozen=True)
class _ComponentStats:
    strata: collections.Counter[StratumKey]
    difficulty: collections.Counter[str]
    n_exception: int
    n_multi_article: int


def item_article_keys(item: AnnotatedGoldenQAItem) -> set[tuple[str, str]]:
    """Return all normalized `(law_id, article_id)` keys referenced by a QA item."""
    keys = {
        (r.law_id.strip().lower(), str(r.article_id).strip().lower())
        for r in item.relevant_articles
    }
    keys.add((item.ground_truth_law_id.strip().lower(), str(item.ground_truth_article_id).strip().lower()))
    return keys


def _build_article_components(items: list[AnnotatedGoldenQAItem]) -> list[list[int]]:
    """Group QA indices into connected components sharing any `(law_id, article_id)`."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    art_owner: dict[tuple[str, str], int] = {}
    for idx, item in enumerate(items):
        for ak in item_article_keys(item):
            if ak in art_owner:
                union(idx, art_owner[ak])
            else:
                art_owner[ak] = idx

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return [groups[k] for k in sorted(groups.keys())]


def _subset_sum_reachability(components: list[list[int]], target_sum: int) -> list[int]:
    """Compute backward subset-sum reachability bitmasks for exact capacity assignment."""
    mask = (1 << (target_sum + 1)) - 1
    reach = [0] * (len(components) + 1)
    reach[-1] = 1
    for i in range(len(components) - 1, -1, -1):
        size = len(components[i])
        reach[i] = (reach[i + 1] | (reach[i + 1] << size)) & mask
    return reach


def stratified_split(
    items: list[AnnotatedGoldenQAItem],
    dev_size: int = 100,
    test_size: int = 400,
    seed: int = 42,
    group_by_article: bool = True,
) -> list[AnnotatedGoldenQAItem]:
    """Assign `dev` and `test` splits preserving strata and guaranteeing zero article overlap."""
    total = len(items)
    if dev_size < 0 or test_size < 0 or dev_size + test_size > total:
        raise ValueError(f"Invalid dev_size ({dev_size}) + test_size ({test_size}) for dataset size ({total})")
    if not group_by_article:
        raise ValueError("group_by_article=False is removed; article-grouped splitting is mandatory to avoid leakage.")

    target_total = dev_size + test_size
    if target_total == 0:
        return [item.model_copy(update={"split": "unassigned"}) for item in items]

    rng = random.Random(seed)
    components = _build_article_components(items)
    rng.shuffle(components)

    # Order rare/multi-item clusters before non-rare singletons so singletons balance remaining capacity
    components.sort(
        key=lambda c: (
            sum(1 for i in c if items[i].tags.has_exception),
            sum(1 for i in c if items[i].tags.is_multi_article),
            len(c) > 1,
            len(c),
        ),
        reverse=True,
    )

    if target_total < total:
        pool_reach = _subset_sum_reachability(components, target_total)
        if not ((pool_reach[0] >> target_total) & 1):
            raise ValueError(
                f"Cannot select exact dev+test={target_total} items without splitting an article component"
            )
        selected_comps: list[list[int]] = []
        picked = 0
        for i, comp in enumerate(components):
            size = len(comp)
            rem_take = target_total - (picked + size)
            can_take = rem_take >= 0 and bool((pool_reach[i + 1] >> rem_take) & 1)
            can_skip = (target_total - picked) >= 0 and bool((pool_reach[i + 1] >> (target_total - picked)) & 1)
            if can_take and (not can_skip or picked < target_total):
                selected_comps.append(comp)
                picked += size
    else:
        selected_comps = components

    if dev_size == 0:
        test_indices = {i for c in selected_comps for i in c}
        return [
            item.model_copy(update={"split": "test" if idx in test_indices else "unassigned"})
            for idx, item in enumerate(items)
        ]
    if test_size == 0:
        dev_indices = {i for c in selected_comps for i in c}
        return [
            item.model_copy(update={"split": "dev" if idx in dev_indices else "unassigned"})
            for idx, item in enumerate(items)
        ]

    dev_reach = _subset_sum_reachability(selected_comps, dev_size)
    if not ((dev_reach[0] >> dev_size) & 1):
        raise ValueError(
            f"Cannot partition into exact dev_size={dev_size} / test_size={test_size} while keeping article groups intact"
        )

    tot_strata: collections.Counter[StratumKey] = collections.Counter()
    tot_diff: collections.Counter[str] = collections.Counter()
    tot_exc = 0
    tot_multi = 0
    comp_stats: list[_ComponentStats] = []
    for comp in selected_comps:
        c_strata: collections.Counter[StratumKey] = collections.Counter()
        c_diff: collections.Counter[str] = collections.Counter()
        c_exc = 0
        c_multi = 0
        for idx in comp:
            it = items[idx]
            key: StratumKey = (it.difficulty, it.tags.has_exception, it.tags.is_multi_article)
            c_strata[key] += 1
            c_diff[it.difficulty] += 1
            c_exc += int(it.tags.has_exception)
            c_multi += int(it.tags.is_multi_article)
            tot_strata[key] += 1
            tot_diff[it.difficulty] += 1
        tot_exc += c_exc
        tot_multi += c_multi
        comp_stats.append(_ComponentStats(c_strata, c_diff, c_exc, c_multi))

    cur_dev_n = 0
    cur_test_n = 0
    dev_strata: collections.Counter[StratumKey] = collections.Counter()
    test_strata: collections.Counter[StratumKey] = collections.Counter()
    dev_diff: collections.Counter[str] = collections.Counter()
    test_diff: collections.Counter[str] = collections.Counter()
    dev_exc = 0
    test_exc = 0
    dev_multi = 0
    test_multi = 0

    def _feature_imbalance(dev_val: int, test_val: int, total_val: int, weight: float) -> float:
        if total_val <= 0:
            return 0.0
        target_dev = total_val * (dev_size / target_total)
        target_test = total_val - target_dev
        prog_gap = abs(dev_val / max(target_dev, 0.5) - test_val / max(target_test, 0.5))
        overshoot = 2.0 * (
            max(0.0, dev_val - target_dev) / max(target_dev, 1.0)
            + max(0.0, test_val - target_test) / max(target_test, 1.0)
        )
        return weight * (prog_gap + overshoot)

    def _assignment_loss(to_dev: bool, comp_idx: int) -> float:
        st = comp_stats[comp_idx]
        size = len(selected_comps[comp_idx])
        next_dev_n = cur_dev_n + (size if to_dev else 0)
        next_test_n = cur_test_n + (0 if to_dev else size)
        next_dev_exc = dev_exc + (st.n_exception if to_dev else 0)
        next_test_exc = test_exc + (0 if to_dev else st.n_exception)
        next_dev_multi = dev_multi + (st.n_multi_article if to_dev else 0)
        next_test_multi = test_multi + (0 if to_dev else st.n_multi_article)

        loss = 4.0 * abs(next_dev_n / dev_size - next_test_n / test_size)
        loss += _feature_imbalance(next_dev_exc, next_test_exc, tot_exc, 5.0)
        loss += _feature_imbalance(next_dev_multi, next_test_multi, tot_multi, 5.0)
        for dkey, tot_d in tot_diff.items():
            dv = dev_diff[dkey] + (st.difficulty[dkey] if to_dev else 0)
            tv = test_diff[dkey] + (0 if to_dev else st.difficulty[dkey])
            loss += _feature_imbalance(dv, tv, tot_d, 3.5)
        for skey, tot_s in tot_strata.items():
            dv = dev_strata[skey] + (st.strata[skey] if to_dev else 0)
            tv = test_strata[skey] + (0 if to_dev else st.strata[skey])
            loss += _feature_imbalance(dv, tv, tot_s, 1.5)
        return loss

    dev_indices: set[int] = set()
    test_indices: set[int] = set()
    for i, comp in enumerate(selected_comps):
        size = len(comp)
        rem_if_dev = dev_size - (cur_dev_n + size)
        can_dev = rem_if_dev >= 0 and bool((dev_reach[i + 1] >> rem_if_dev) & 1)
        rem_if_test = dev_size - cur_dev_n
        can_test = rem_if_test >= 0 and bool((dev_reach[i + 1] >> rem_if_test) & 1)

        if can_dev and not can_test:
            choose_dev = True
        elif can_test and not can_dev:
            choose_dev = False
        else:
            choose_dev = _assignment_loss(True, i) <= _assignment_loss(False, i)

        st = comp_stats[i]
        if choose_dev:
            dev_indices.update(comp)
            cur_dev_n += size
            dev_exc += st.n_exception
            dev_multi += st.n_multi_article
            dev_diff.update(st.difficulty)
            dev_strata.update(st.strata)
        else:
            test_indices.update(comp)
            cur_test_n += size
            test_exc += st.n_exception
            test_multi += st.n_multi_article
            test_diff.update(st.difficulty)
            test_strata.update(st.strata)

    return [
        item.model_copy(update={"split": "dev" if idx in dev_indices else ("test" if idx in test_indices else "unassigned")})
        for idx, item in enumerate(items)
    ]
