"""测试短语表抽取。"""
from src.ibm_model import IBMModel1
from src.phrase_table import PhraseTable, extract_phrases_from_alignment


class TestPhraseExtraction:
    def test_extract_single_word_phrases(self):
        """单词对齐应能抽出单字短语对。"""
        alignment = [(0, 0), (1, 1), (2, 2)]
        src = ["我", "是", "学生"]
        tgt = ["i", "am", "student"]
        phrases = extract_phrases_from_alignment(src, tgt, alignment)
        phrase_set = {(tuple(f), tuple(e)) for f, e in phrases}
        assert (("我",), ("i",)) in phrase_set
        assert (("是",), ("am",)) in phrase_set
        assert (("学生",), ("student",)) in phrase_set

    def test_extract_multi_word_phrases(self):
        """连续对齐应能抽出多词短语。"""
        alignment = [(0, 0), (1, 1), (2, 2), (3, 3)]
        src = ["今天", "天气", "很", "好"]
        tgt = ["today", "weather", "is", "good"]
        phrases = extract_phrases_from_alignment(src, tgt, alignment)
        phrase_set = {(tuple(f), tuple(e)) for f, e in phrases}
        assert (("今天", "天气", "很", "好"), ("today", "weather", "is", "good")) in phrase_set
        assert (("今天", "天气"), ("today", "weather")) in phrase_set

    def test_consistency_violation_not_extracted(self):
        """违反一致性的短语对不应被抽取。

        交叉对齐 0→1, 1→0（A 对齐到 Y，B 对齐到 X）：
        - 单词对 (A, X) 不一致：A 的对齐点 (位置1=Y) 落在目标短语 [X] 之外。
        - 单词对 (B, Y) 不一致：同理。
        - 整句对 (AB, XY) 一致（所有对齐点都在内部），会被抽取。
        """
        alignment = [(0, 1), (1, 0)]
        src = ["A", "B"]
        tgt = ["X", "Y"]
        phrases = extract_phrases_from_alignment(src, tgt, alignment)
        phrase_set = {(tuple(f), tuple(e)) for f, e in phrases}
        # 不一致的单字对不应出现
        assert (("A",), ("X",)) not in phrase_set
        assert (("B",), ("Y",)) not in phrase_set
        # 而交叉实际对应的双字对（A,Y）和（B,X）应被抽出
        assert (("A",), ("Y",)) in phrase_set
        assert (("B",), ("X",)) in phrase_set


class TestPhraseTable:
    def test_build_and_score(self, tiny_parallel):
        ibm = IBMModel1()
        ibm.train(tiny_parallel, iters=5)
        aligned = []
        for src, tgt in tiny_parallel:
            a = ibm.align(src, tgt)
            aligned.append((src, tgt, a))
        pt = PhraseTable()
        pt.build(aligned)
        score = pt.score(["我"], ["i"])
        assert score is not None
        assert 0.0 < score.direct <= 1.0
        assert 0.0 < score.inverse <= 1.0

    def test_unknown_phrase_returns_none(self, tiny_parallel):
        ibm = IBMModel1()
        ibm.train(tiny_parallel, iters=3)
        aligned = [(s, t, ibm.align(s, t)) for s, t in tiny_parallel]
        pt = PhraseTable()
        pt.build(aligned)
        score = pt.score(["不存在的词"], ["nonexistent"])
        assert score is None
