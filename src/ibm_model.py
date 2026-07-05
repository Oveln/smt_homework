"""IBM Model 1/2：基于 EM 算法的词对齐模型。

知识点：
- 词对齐（word alignment）：找出双语句子中词与词的对应关系，是 SMT 的基础。
- IBM Model 1：最简单的翻译概率模型，只建模词翻译概率 t(f|e)，
  不考虑词序。优点是 EM 有闭式解，可高效训练。
- IBM Model 2：在 Model 1 基础上引入对齐位置概率 a(i|j,l,m)。
- EM 算法（Expectation-Maximization）：
    * E 步：在当前参数下，计算每个隐变量（对齐）的期望计数。
    * M 步：用期望计数更新参数（归一化）。
    * 迭代直至收敛。

约定（SMT 标准，参考 Koehn《Statistical Machine Translation》）：
- 源语言记 f（本文为中文），目标语言记 e（本文为英文）。
- t(f|e) = 在目标词是 e 时，源词是 f 的概率。
- 引入 NULL 词 e_0 表示"对空"（源词没有对应目标词）。
"""
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List, Tuple

NULL_TOKEN = "<null>"


class IBMModel1:
    """IBM Model 1 词对齐模型。"""

    def __init__(self):
        # translation_table[e][f] = t(f|e)
        self.translation_table: Dict[str, Dict[str, float]] = defaultdict(dict)

    def train(
        self,
        pairs: List[Tuple[List[str], List[str]]],
        iters: int = 10,
    ) -> None:
        """用 EM 算法训练翻译概率表。

        Args:
            pairs: (源句 tokens, 目标句 tokens) 列表。
            iters: EM 迭代轮数。
        """
        if not pairs:
            return

        # 收集词汇表
        src_vocab = set()
        for src, _ in pairs:
            src_vocab.update(src)

        # 初始化 t(f|e) 为均匀分布：1 / |F|
        # 注意：对每个 e，所有可能的 f（含 NULL）概率相等
        init_prob = 1.0 / (len(src_vocab) + 1)  # +1 for NULL
        # 用 defaultdict 实现 "查不到时返回 init_prob"
        t: Dict[str, Dict[str, float]] = defaultdict(
            lambda: defaultdict(lambda: init_prob)
        )

        for _ in range(iters):
            # count(f, e) 和 total(e)
            count: Dict[str, Dict[str, float]] = defaultdict(
                lambda: defaultdict(float)
            )
            total: Dict[str, float] = defaultdict(float)

            for src, tgt in pairs:
                # s_total 用于归一化：对每个源词 f，分母是 Σ_i t(f | e_i)
                # 其中 e_i ∈ tgt ∪ {NULL}
                tgt_with_null = list(tgt) + [NULL_TOKEN]

                # 先计算每个源词的归一化分母
                s_total: Dict[str, float] = defaultdict(float)
                for f in src:
                    for e in tgt_with_null:
                        s_total[f] += t[e][f]

                # E 步：累加期望计数
                for f in src:
                    if s_total[f] == 0:
                        continue
                    for e in tgt_with_null:
                        c = t[e][f] / s_total[f]
                        count[e][f] += c
                        total[e] += c

            # M 步：归一化更新 t
            for e in count:
                for f in count[e]:
                    t[e][f] = count[e][f] / total[e] if total[e] > 0 else 0.0

        # 把 defaultdict 转成普通 dict 存储（只保留非零项）
        self.translation_table = defaultdict(dict)
        for e, fdict in t.items():
            for f, p in fdict.items():
                if p > 0:
                    self.translation_table[e][f] = p

    def t(self, f: str, e: str) -> float:
        """查询翻译概率 t(f|e)。未见过的返回均匀小值。"""
        if e in self.translation_table and f in self.translation_table[e]:
            return self.translation_table[e][f]
        # 未登录：返回小均匀值，避免 0 概率导致解码失败
        return 1e-6

    def align(
        self, src: List[str], tgt: List[str]
    ) -> List[Tuple[int, int]]:
        """贪心对齐：每个源词对齐到 t(f|e) 最大的目标词位置。

        Returns:
            [(源位置, 目标位置), ...]，位置均从 0 开始。
            目标位置 = len(tgt) 表示对齐到 NULL（对空），此类对齐被过滤。
        """
        tgt_with_null = list(tgt) + [NULL_TOKEN]
        alignment = []
        for j, f in enumerate(src):
            best_i, best_p = 0, -1.0
            for i, e in enumerate(tgt_with_null):
                p = self.t(f, e)
                if p > best_p:
                    best_p, best_i = p, i
            # 只记录非 NULL 的对齐（NULL 对齐不用于短语抽取）
            if best_i < len(tgt):
                alignment.append((j, best_i))
        return alignment


class IBMModel2(IBMModel1):
    """IBM Model 2：在 Model 1 基础上引入对齐位置概率 a(i | j, l, m)。

    其中 i = 目标词位置（含 0=对空），j = 源词位置，
    l = 目标句长度，m = 源句长度。

    训练用 EM 联合更新 t 和 a。先用 Model 1 的 t 做初始化更稳定。
    """

    def __init__(self):
        super().__init__()
        # alignment_table[(l, m)][j][i] = a(i | j, l, m)
        self.alignment_table: Dict[
            Tuple[int, int], Dict[int, Dict[int, float]]
        ] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))

    def train(
        self,
        pairs: List[Tuple[List[str], List[str]]],
        iters: int = 10,
    ) -> None:
        if not pairs:
            return

        # 阶段 1：用 Model 1 训练 t 作为初始化（更稳定）
        base = IBMModel1()
        base.train(pairs, iters=max(1, iters // 2))
        t: Dict[str, Dict[str, float]] = deepcopy(dict(base.translation_table))

        for _ in range(iters):
            count_t: Dict[str, Dict[str, float]] = defaultdict(
                lambda: defaultdict(float)
            )
            total_t: Dict[str, float] = defaultdict(float)
            count_a: Dict[Tuple[int, int], Dict[int, Dict[int, float]]] = \
                defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
            total_a: Dict[Tuple[int, int], Dict[int, float]] = \
                defaultdict(lambda: defaultdict(float))

            for src, tgt in pairs:
                m = len(src)
                l = len(tgt)
                tgt_with_null = list(tgt) + [NULL_TOKEN]
                L = l + 1  # 含 NULL

                for j, f in enumerate(src):
                    # 分母 = Σ_i t(f|e_i) * a(i|j,l,m)
                    denom = 0.0
                    for i in range(L):
                        e = tgt_with_null[i]
                        t_val = self._t_lookup(t, f, e)
                        a_val = self._a_lookup(l, m, j, i, L)
                        denom += t_val * a_val
                    if denom == 0:
                        continue
                    # E 步
                    for i in range(L):
                        e = tgt_with_null[i]
                        t_val = self._t_lookup(t, f, e)
                        a_val = self._a_lookup(l, m, j, i, L)
                        c = (t_val * a_val) / denom
                        count_t[e][f] += c
                        total_t[e] += c
                        count_a[(l, m)][j][i] += c
                        total_a[(l, m)][j] += c

            # M 步：更新 t
            for e in count_t:
                for f in count_t[e]:
                    if e not in t:
                        t[e] = {}
                    t[e][f] = count_t[e][f] / total_t[e] if total_t[e] > 0 else 0.0

            # M 步：更新 a
            for (l, m), jdict in count_a.items():
                for j, idict in jdict.items():
                    for i in idict:
                        self.alignment_table[(l, m)][j][i] = (
                            idict[i] / total_a[(l, m)][j]
                            if total_a[(l, m)][j] > 0 else 0.0
                        )

        self.translation_table = defaultdict(dict)
        for e, fdict in t.items():
            for f, p in fdict.items():
                if p > 0:
                    self.translation_table[e][f] = p

    def _t_lookup(self, t, f, e):
        if e in t and f in t[e]:
            return t[e][f]
        return 1e-6

    def _a_lookup(self, l, m, j, i, L):
        if (l, m) in self.alignment_table and \
           j in self.alignment_table[(l, m)] and \
           i in self.alignment_table[(l, m)][j]:
            return self.alignment_table[(l, m)][j][i]
        # 均匀初始化
        return 1.0 / L

    def align(
        self, src: List[str], tgt: List[str]
    ) -> List[Tuple[int, int]]:
        """用 t 和 a 联合打分的对齐。"""
        m = len(src)
        l = len(tgt)
        tgt_with_null = list(tgt) + [NULL_TOKEN]
        L = l + 1
        alignment = []
        for j, f in enumerate(src):
            best_i, best_p = 0, -1.0
            for i in range(L):
                e = tgt_with_null[i]
                p = self.t(f, e) * self._a_lookup(l, m, j, i, L)
                if p > best_p:
                    best_p, best_i = p, i
            if best_i < l:
                alignment.append((j, best_i))
        return alignment
