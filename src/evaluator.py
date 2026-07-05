"""BLEU 评测。

知识点：
- BLEU（Bilingual Evaluation Understudy）：机器翻译标准评测指标。
- modified n-gram precision：截断的 n-gram 精确率（不能靠重复高频词作弊）。
- brevity penalty (BP)：惩罚过短译文，避免靠短句刷高 precision。
- BLEU = BP * exp(Σ_n w_n * log p_n)，通常 n=1..4，权重均匀。
- 平滑：当某阶 p_n = 0 时，加上 ε 避免对数爆炸。
"""
import math
from collections import Counter
from typing import List


def _modified_ngram_precision(
    hyp: List[str], refs: List[List[str]], n: int
) -> tuple:
    """计算 n-gram modified precision 的命中数和总数。"""
    # 译文的 n-gram 计数
    hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
    if not hyp_ngrams:
        return 0, 0
    # 每个参考的 n-gram 计数
    ref_ngrams_list = [
        Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        for r in refs
    ]
    # 对每个译文 n-gram，clip 到参考中的最大计数
    clipped = 0
    total = 0
    for ngram, c in hyp_ngrams.items():
        max_ref = max((rn.get(ngram, 0) for rn in ref_ngrams_list), default=0)
        clipped += min(c, max_ref)
        total += c
    return clipped, total


def _closest_ref_length(hyp_len: int, refs: List[List[str]]) -> int:
    """找长度最接近译文的参考长度。"""
    ref_lens = [len(r) for r in refs]
    return min(ref_lens, key=lambda l: (abs(l - hyp_len), l))


def _brevity_penalty(hyp_len: int, ref_len: int) -> float:
    if hyp_len > ref_len:
        return 1.0
    if hyp_len == 0:
        return 0.0
    return math.exp(1 - ref_len / hyp_len)


def bleu(
    hyp: List[str],
    refs: List[List[str]],
    max_n: int = 4,
    smooth: float = 1e-9,
) -> float:
    """单句 BLEU 分数。

    Args:
        hyp: 译文 token 列表。
        refs: 参考译文列表（每个是 token 列表），至少 1 个。
        max_n: 最大 n-gram 阶数，默认 4。
        smooth: 平滑常数，避免某阶 precision=0 时对数为 -inf。
    """
    if not hyp or not refs:
        return 0.0

    log_precisions = 0.0
    used_orders = 0
    for n in range(1, max_n + 1):
        clipped, total = _modified_ngram_precision(hyp, refs, n)
        if total == 0:
            # 该阶 n-gram 在译文中不存在（句子太短）：视为中性，不参与几何平均
            continue
        # 平滑：分子加 smooth，避免某阶命中为 0 时对数爆炸
        p = (clipped + smooth) / (total + smooth)
        log_precisions += math.log(max(p, 1e-12))
        used_orders += 1
    if used_orders == 0:
        return 0.0
    avg = log_precisions / used_orders

    ref_len = _closest_ref_length(len(hyp), refs)
    bp = _brevity_penalty(len(hyp), ref_len)
    return bp * math.exp(avg)


def corpus_bleu(
    hyps: List[List[str]],
    refs: List[List[List[str]]],
    max_n: int = 4,
    smooth: float = 1e-9,
) -> float:
    """语料级 BLEU：累加所有句子的 n-gram 命中再统一计算。

    Args:
        hyps: 译文列表。
        refs: 对应的参考列表，refs[i] 是第 i 句的多个参考。
    """
    if not hyps:
        return 0.0

    total_clipped = [0] * max_n
    total_count = [0] * max_n
    hyp_len_sum = 0
    ref_len_sum = 0

    for hyp, hyp_refs in zip(hyps, refs):
        if not hyp or not hyp_refs:
            continue
        for n in range(1, max_n + 1):
            c, t = _modified_ngram_precision(hyp, hyp_refs, n)
            total_clipped[n - 1] += c
            total_count[n - 1] += t
        hyp_len_sum += len(hyp)
        ref_len_sum += _closest_ref_length(len(hyp), hyp_refs)

    if hyp_len_sum == 0:
        return 0.0

    log_precisions = 0.0
    used_orders = 0
    for n in range(max_n):
        if total_count[n] == 0:
            # 该阶 n-gram 在整个语料中不存在：视为中性，不参与几何平均
            continue
        p = (total_clipped[n] + smooth) / (total_count[n] + smooth)
        log_precisions += math.log(max(p, 1e-12))
        used_orders += 1
    if used_orders == 0:
        return 0.0
    avg = log_precisions / used_orders
    bp = _brevity_penalty(hyp_len_sum, ref_len_sum)
    return bp * math.exp(avg)
