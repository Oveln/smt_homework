"""n-gram 语言模型与 Kneser-Ney 平滑。

知识点：
- n-gram 模型：用前 n-1 个词预测第 n 个词。P(w_i | w_{i-n+1}..w_{i-1})。
- 数据稀疏：很多 n-gram 在训练集中未出现，概率为 0，需平滑。
- Kneser-Ney 平滑（Interpolated）：高阶用 absolute discounting 插值低阶；
  一阶用 continuation probability（词出现在多少个不同上下文中），
  能更准确地建模"短语接续"。
"""
import ast
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

BOS = "<s>"
EOS = "</s>"


class NGramLM:
    """n-gram 语言模型，Interpolated Kneser-Ney 平滑。"""

    def __init__(self, n: int = 3, discount: float = 0.75):
        self.n = n
        self.discount = discount
        self.trained = False
        # 各阶计数：context (tuple) -> {word: count}
        self.counts: List[Dict[tuple, Dict[str, int]]] = []
        # 各阶 context 总数：context -> total count
        self.context_total: List[Dict[tuple, int]] = []
        # KN continuation 计数（一阶用）：word -> 出现过的不同前缀数
        self.continuation_count: Dict[str, int] = defaultdict(int)
        # 总的不同 word 类型数（用于一阶分母）
        self.vocab_size: int = 0
        # 续接计数总和（一阶 continuation probability 归一化分母）
        self._continuation_sum: int = 1

    def train(self, sentences: List[List[str]]) -> None:
        """训练 n-gram 模型，统计 1~n 阶计数。"""
        # 初始化 1~n 阶的计数表
        self.counts = [defaultdict(lambda: defaultdict(int)) for _ in range(self.n)]
        self.context_total = [defaultdict(int) for _ in range(self.n)]

        # KN continuation 统计：每个 word 前出现过多少个不同前缀词
        # bigram_prefixes[word] = {前缀词集合}
        word_types = set()
        bigram_prefixes: Dict[str, set] = defaultdict(set)

        for sent in sentences:
            # 加边界符号：<s>...<s> w1 w2 ... wk </s>
            tokens = [BOS] * (self.n - 1) + list(sent) + [EOS]
            word_types.update(sent)
            word_types.add(EOS)
            # 统计 1~n 阶 n-gram
            for order in range(1, self.n + 1):
                for i in range(len(tokens) - order + 1):
                    ngram = tuple(tokens[i:i + order])
                    context = ngram[:-1]
                    word = ngram[-1]
                    self.counts[order - 1][context][word] += 1
                    self.context_total[order - 1][context] += 1
                    if order == 2:
                        # continuation：word 前出现过的不同前缀词
                        prefix_word = context[0] if context else ""
                        bigram_prefixes[word].add(prefix_word)

        # 把每个 word 的不同前缀数记为 continuation count
        for w, prefixes in bigram_prefixes.items():
            self.continuation_count[w] = len(prefixes)

        self.vocab_size = len(word_types) + 1  # +1 for smoothing
        # 续接计数总和（一阶 continuation probability 的归一化分母）
        self._continuation_sum = sum(self.continuation_count.values())
        if self._continuation_sum == 0:
            self._continuation_sum = 1

        self.trained = True

    def _abs_discount_prob(
        self, word: str, context: tuple, order: int
    ) -> float:
        """Interpolated Kneser-Ney 概率。

        递归：高阶 = max(count - D, 0) / context_total + λ * P_lower(word | context[1:])
        一阶用 continuation probability。
        """
        if order == 1:
            # 一阶：continuation probability
            n1p = self.continuation_count.get(word, 0)
            return max(n1p, 0) / self._continuation_sum

        ctx_counts = self.counts[order - 1].get(context, {})
        ctx_total = self.context_total[order - 1].get(context, 0)
        if ctx_total == 0:
            # 上下文未见，回退到低阶
            return self._abs_discount_prob(word, context[1:], order - 1)

        # positive count: context 中有多少个不同 word（用于插值权重 λ）
        n1_plus = len(ctx_counts)
        D = self.discount
        lam = (D * n1_plus) / ctx_total if ctx_total > 0 else 0.0

        # 主项
        c = ctx_counts.get(word, 0)
        main = max(c - D, 0.0) / ctx_total
        # 插值低阶
        lower = self._abs_discount_prob(word, context[1:], order - 1)
        return main + lam * lower

    def log_prob_word(self, word: str, context: List[str]) -> float:
        """P(word | context) 的对数概率。context 是前 n-1 个词。"""
        if not self.trained:
            raise RuntimeError("语言模型未训练")
        # context 截断到 n-1 长度
        ctx = tuple(context[-(self.n - 1):]) if self.n > 1 else tuple()
        p = self._abs_discount_prob(word, ctx, self.n)
        p = max(p, 1e-12)
        return math.log(p)

    def log_prob(self, sentence: List[str]) -> float:
        """整句对数概率（含 BOS/EOS 边界）。"""
        if not self.trained:
            raise RuntimeError("语言模型未训练")
        tokens = [BOS] * (self.n - 1) + list(sentence) + [EOS]
        total = 0.0
        for i in range(self.n - 1, len(tokens)):
            context = tuple(tokens[i - (self.n - 1):i]) if self.n > 1 else tuple()
            word = tokens[i]
            total += self.log_prob_word(word, list(context))
        return total

    def save(self, path: str) -> None:
        """保存到 JSON 文件。"""
        # defaultdict 不能直接序列化，转普通 dict
        # tuple key 用 repr() 转为字符串（如 ('i', 'like')），加载时用 ast.literal_eval 还原
        data = {
            "n": self.n,
            "discount": self.discount,
            "counts": [
                {repr(k): dict(v) for k, v in order.items()}
                for order in self.counts
            ],
            "context_total": [
                {repr(k): v for k, v in order.items()}
                for order in self.context_total
            ],
            "continuation_count": dict(self.continuation_count),
            "vocab_size": self.vocab_size,
            "continuation_sum": getattr(self, "_continuation_sum", 1),
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def load(self, path: str) -> None:
        """从 JSON 文件加载。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.n = data["n"]
        self.discount = data["discount"]
        self.counts = []
        for order in data["counts"]:
            d = {}
            for k, v in order.items():
                # repr 存的字符串形如 "('i', 'like')"，用 literal_eval 安全还原
                ctx = tuple(ast.literal_eval(k))
                d[ctx] = v
            self.counts.append(d)
        self.context_total = []
        for order in data["context_total"]:
            d = {}
            for k, v in order.items():
                ctx = tuple(ast.literal_eval(k))
                d[ctx] = v
            self.context_total.append(d)
        self.continuation_count = defaultdict(int, data["continuation_count"])
        self.vocab_size = data["vocab_size"]
        self._continuation_sum = data.get("continuation_sum", 1)
        self.trained = True
