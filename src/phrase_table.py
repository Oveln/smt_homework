"""短语表抽取与打分。

知识点：
- 短语抽取（phrase extraction）：从词对齐中启发式地抽取双语短语对。
- 一致性条件（consistency）：短语对 (f_i..f_j, e_i'..e_j') 一致，当且仅当
  短语内的所有词的对齐点都落在对方短语内，且短语内每个词至少有一个对齐。
- 短语翻译概率：φ(f̄|ē) = count(f̄, ē) / Σ_{f̄'} count(f̄', ē)。
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

Phrase = Tuple[str, ...]


@dataclass
class PhraseScore:
    """一个短语对的打分。"""
    direct: float   # φ(f̄ | ē) = p(源短语 | 目标短语)
    inverse: float  # φ(ē | f̄) = p(目标短语 | 源短语)
    count: int      # 共现次数


def extract_phrases_from_alignment(
    src: List[str],
    tgt: List[str],
    alignment: List[Tuple[int, int]],
    max_phrase_len: int = 7,
) -> List[Tuple[List[str], List[str]]]:
    """从单个句对的词对齐中抽取一致的双语短语对。

    算法（参考 Koehn 2010, ch.5）：
    遍历所有可能的源短语区间 [i_s, i_e]，找出对应的目标短语区间
    [j_s, j_e]，检查一致性。

    Args:
        src: 源句 tokens。
        tgt: 目标句 tokens。
        alignment: [(源位置, 目标位置), ...]。
        max_phrase_len: 短语最大长度（词数）。

    Returns:
        [(源短语, 目标短语), ...]，每个是 token 列表。
    """
    # 构建对齐的快速查找结构
    src_to_tgt: Dict[int, Set[int]] = defaultdict(set)
    tgt_to_src: Dict[int, Set[int]] = defaultdict(set)
    for s_pos, t_pos in alignment:
        src_to_tgt[s_pos].add(t_pos)
        tgt_to_src[t_pos].add(s_pos)

    phrases = []
    src_len = len(src)

    for i_s in range(src_len):
        for i_e in range(i_s, min(i_s + max_phrase_len, src_len)):
            # 找出源短语 [i_s..i_e] 中所有源词对应的目标位置
            tgt_positions: Set[int] = set()
            for p in range(i_s, i_e + 1):
                tgt_positions |= src_to_tgt.get(p, set())
            if not tgt_positions:
                continue  # 源短语没有对齐，跳过
            # 目标短语区间
            j_s = min(tgt_positions)
            j_e = max(tgt_positions)
            # 一致性检查：目标短语 [j_s..j_e] 内的所有目标词，
            # 它们对齐的源词都必须落在 [i_s..i_e] 内
            consistent = True
            for p in range(j_s, j_e + 1):
                for s_pos in tgt_to_src.get(p, set()):
                    if s_pos < i_s or s_pos > i_e:
                        consistent = False
                        break
                if not consistent:
                    break
            if not consistent:
                continue
            # 长度限制
            if (j_e - j_s + 1) > max_phrase_len:
                continue
            phrases.append(
                (src[i_s:i_e + 1], tgt[j_s:j_e + 1])
            )
    return phrases


class PhraseTable:
    """双语短语表。"""

    def __init__(self):
        # pair_count[(f_phrase, e_phrase)] = 次数
        self.pair_count: Dict[Tuple[Phrase, Phrase], int] = defaultdict(int)
        # 用于归一化：e_total[e_phrase], f_total[f_phrase]
        self.e_total: Dict[Phrase, int] = defaultdict(int)
        self.f_total: Dict[Phrase, int] = defaultdict(int)

    def build(
        self,
        aligned_pairs: List[Tuple[List[str], List[str], List[Tuple[int, int]]]],
        max_phrase_len: int = 7,
    ) -> None:
        """从对齐后的句对集合构建短语表。

        Args:
            aligned_pairs: [(src, tgt, alignment), ...]
        """
        for src, tgt, alignment in aligned_pairs:
            phrases = extract_phrases_from_alignment(
                src, tgt, alignment, max_phrase_len
            )
            for f_phr, e_phr in phrases:
                f_key = tuple(f_phr)
                e_key = tuple(e_phr)
                self.pair_count[(f_key, e_key)] += 1
                self.e_total[e_key] += 1
                self.f_total[f_key] += 1

    def score(self, src_phrase: List[str], tgt_phrase: List[str]) -> PhraseScore:
        """查询短语对 (src_phrase, tgt_phrase) 的打分。

        Args:
            src_phrase: 源语言短语（f̄）。
            tgt_phrase: 目标语言短语（ē）。

        Returns:
            PhraseScore 或 None（未见过该短语对）。
        """
        f_key = tuple(src_phrase)
        e_key = tuple(tgt_phrase)
        key = (f_key, e_key)
        if key not in self.pair_count:
            return None
        c = self.pair_count[key]
        # φ(f|e) = count(f,e) / Σ_{f'} count(f', e)
        direct = c / self.e_total[e_key] if self.e_total[e_key] > 0 else 0.0
        # φ(e|f) = count(f,e) / Σ_{e'} count(f, e')
        inverse = c / self.f_total[f_key] if self.f_total[f_key] > 0 else 0.0
        return PhraseScore(direct=direct, inverse=inverse, count=c)

    def get_by_src(self, src_phrase: List[str]) -> Dict[Phrase, PhraseScore]:
        """给定源短语，返回所有候选目标短语及其打分。"""
        f_key = tuple(src_phrase)
        result = {}
        for (f, e), c in self.pair_count.items():
            if f == f_key:
                direct = c / self.e_total[e] if self.e_total[e] > 0 else 0.0
                inverse = c / self.f_total[f] if self.f_total[f] > 0 else 0.0
                result[e] = PhraseScore(direct=direct, inverse=inverse, count=c)
        return result
