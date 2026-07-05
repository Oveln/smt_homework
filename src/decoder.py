"""Beam Search 堆栈解码器。

知识点：
- 解码（decoding）：给定源句，搜索得分最高的目标译文。是 SMT 最复杂的部分。
- 堆栈解码（stack decoding）：以"源短语覆盖状态"为分层依据，每层保留 top-K 假设。
- 对数线性模型（log-linear model）：
    score = w_lm * LM(ē) + w_tm * log φ(f̄|ē) + w_inv * log φ(ē|f̄)
            + w_dist * dist + w_lp * log|ē|
  其中：
    LM(ē) = 目标译文的语言模型对数概率
    φ = 短语翻译概率
    dist = 调序惩罚（重新排列的距离）
    log|ē| = 词数奖励（避免过短）

算法（简化版 Beam Search，基于覆盖位的状态搜索）：
1. 初始状态：覆盖位为空，译文为空。
2. 每步从当前状态扩展：选一个未覆盖的源短语区间，查短语表得候选译文，
   增量打分。
3. 剪枝：按覆盖状态分组，每组保留 top-K。
4. 当覆盖位全部覆盖，加入完成栈。
5. 从完成栈取最高分。
"""
import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.language_model import BOS
from src.phrase_table import PhraseTable


@dataclass(order=True)
class _Hypothesis:
    """一个解码假设。order by score for heapq（最大堆用负分）。"""
    score: float
    coverage: frozenset = field(compare=False)   # 已覆盖的源词位置
    target: Tuple[str, ...] = field(compare=False)  # 已生成的目标词
    last_end: int = field(compare=False)         # 上一个扩展的源短语结束位置（调序惩罚用）
    lm_state: Tuple[str, ...] = field(compare=False)  # LM 上下文（最后 n-1 个词）


class BeamSearchDecoder:
    """基于覆盖位的 Beam Search 解码器。"""

    def __init__(
        self,
        phrase_table: PhraseTable,
        lm,
        weights: Optional[Dict[str, float]] = None,
        beam: int = 50,
        max_phrase_len: int = 7,
        max_target_len: int = 60,
    ):
        self.pt = phrase_table
        self.lm = lm
        self.w = weights or {
            "lm": 1.0,        # 语言模型权重（通常最大）
            "tm": 0.5,        # φ(f̄|ē)
            "inv": 0.5,       # φ(ē|f̄)
            "dist": -0.3,     # 调序惩罚（负值）
            "lp": 0.0,        # 词数奖励
        }
        self.beam = beam
        self.max_phrase_len = max_phrase_len
        self.max_target_len = max_target_len

    def _phrase_candidates(self, src: List[str]) -> List[Tuple[range, Tuple[str, ...], float, float]]:
        """枚举所有源短语区间 [i,j] 的候选译文。

        Returns:
            [(覆盖区间 range, 目标短语, log φ(f̄|ē), log φ(ē|f̄)), ...]
        """
        candidates = []
        n = len(src)
        for i in range(n):
            for j in range(i, min(i + self.max_phrase_len, n)):
                src_phrase = src[i:j + 1]
                options = self.pt.get_by_src(src_phrase)
                # 该源短语区间无候选译文：跳过该区间
                if not options:
                    continue
                for e_phrase, score in options.items():
                    log_direct = math.log(max(score.direct, 1e-12))
                    log_inverse = math.log(max(score.inverse, 1e-12))
                    candidates.append(
                        (range(i, j + 1), tuple(e_phrase), log_direct, log_inverse)
                    )
        return candidates

    def decode(self, src: List[str]) -> List[str]:
        """解码，返回 1-best 译文。"""
        nbest = self.decode_nbest(src, n=1)
        return nbest[0] if nbest else []

    def decode_nbest(self, src: List[str], n: int = 1) -> List[List[str]]:
        """Beam Search，返回 top-n 译文。"""
        if not src:
            return []
        candidates = self._phrase_candidates(src)
        if not candidates:
            # 完全没有短语候选，返回空（或可加 fallback）
            return [[]]

        n_src = len(src)
        full = frozenset(range(n_src))

        # 初始假设
        init = _Hypothesis(
            score=0.0,
            coverage=frozenset(),
            target=(),
            last_end=-1,
            lm_state=(BOS,),
        )
        # 用列表模拟堆栈，按 coverage 分层剪枝
        stacks: Dict[frozenset, List[_Hypothesis]] = {
            frozenset(): [init]
        }
        completed: List[_Hypothesis] = []

        # 简化：用一个全局 stack 迭代扩展，直到没有新假设
        # 为控制复杂度，限制总迭代轮数 = n_src（每轮至少覆盖一个新词）
        for _ in range(n_src + 2):
            new_stacks: Dict[frozenset, List[_Hypothesis]] = {}
            for cov, hyps in stacks.items():
                for hyp in hyps:
                    # 尝试所有候选短语
                    for span, e_phrase, log_d, log_i in candidates:
                        # 检查与已覆盖区域不重叠
                        span_set = frozenset(span)
                        if span_set & hyp.coverage:
                            continue
                        new_cov = hyp.coverage | span_set
                        # 调序惩罚：跨度距离
                        if hyp.last_end >= 0:
                            dist = abs(span.start - (hyp.last_end + 1))
                        else:
                            dist = 0
                        # 增量 LM 打分
                        lm_score = 0.0
                        ctx = list(hyp.lm_state)
                        new_state = list(ctx)
                        for w in e_phrase:
                            lm_score += self.lm.log_prob_word(w, ctx)
                            ctx = ctx + [w]
                            ctx = ctx[-(self.lm.n - 1):] if self.lm.n > 1 else []
                            new_state.append(w)
                        new_state = tuple(new_state[-(self.lm.n - 1):]) if self.lm.n > 1 else (BOS,)

                        new_target = hyp.target + e_phrase
                        if len(new_target) > self.max_target_len:
                            continue

                        new_score = (
                            hyp.score
                            + self.w["lm"] * lm_score
                            + self.w["tm"] * log_d
                            + self.w["inv"] * log_i
                            + self.w["dist"] * dist
                        )
                        new_hyp = _Hypothesis(
                            score=new_score,
                            coverage=new_cov,
                            target=new_target,
                            last_end=span.stop - 1,
                            lm_state=new_state,
                        )
                        if new_cov == full:
                            completed.append(new_hyp)
                        else:
                            new_stacks.setdefault(new_cov, []).append(new_hyp)
            # 每层剪枝：保留 top-K
            for cov in new_stacks:
                new_stacks[cov] = heapq.nlargest(
                    self.beam, new_stacks[cov], key=lambda h: h.score
                )
            # 合并到全局 stacks（按 coverage 合并）
            merged: Dict[frozenset, List[_Hypothesis]] = {}
            all_covs = set(stacks.keys()) | set(new_stacks.keys())
            for cov in all_covs:
                combined = stacks.get(cov, []) + new_stacks.get(cov, [])
                if combined:
                    merged[cov] = heapq.nlargest(
                        self.beam, combined, key=lambda h: h.score
                    )
            stacks = merged

        # 没有完整覆盖的假设：取覆盖最多的最高分作为 fallback
        if not completed:
            for cov, hyps in stacks.items():
                completed.extend(hyps)
        if not completed:
            return [[]]
        # top-n
        top = heapq.nlargest(n, completed, key=lambda h: h.score)
        return [list(h.target) for h in top]
