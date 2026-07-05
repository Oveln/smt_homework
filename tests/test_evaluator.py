"""测试 BLEU 评测。"""
import pytest
from src.evaluator import bleu, corpus_bleu


class TestBLEU:
    def test_perfect_match_is_one(self):
        """译文与参考完全一致，BLEU 应为 1.0。"""
        hyp = ["the", "cat", "sits", "on", "the", "mat"]
        ref = ["the", "cat", "sits", "on", "the", "mat"]
        score = bleu(hyp, [ref])
        assert abs(score - 1.0) < 1e-6

    def test_zero_match_is_zero(self):
        """完全不同的词，BLEU 应接近 0。"""
        hyp = ["aaa", "bbb", "ccc", "ddd", "eee"]
        ref = ["xxx", "yyy", "zzz", "www", "vvv"]
        score = bleu(hyp, [ref])
        assert score < 0.01

    def test_partial_match_between_zero_one(self):
        hyp = ["the", "cat", "sits", "wrong", "word"]
        ref = ["the", "cat", "sits", "on", "mat"]
        score = bleu(hyp, [ref])
        assert 0.0 < score < 1.0

    def test_brevity_penalty_short(self):
        """译文过短应受 brevity penalty 惩罚。"""
        hyp = ["the", "cat"]
        ref = ["the", "cat", "sits", "on", "the", "mat"]
        score = bleu(hyp, [ref])
        assert score < 1.0

    def test_multiple_references(self):
        hyp = ["the", "cat", "sits", "on", "the", "mat"]
        refs = [
            ["a", "cat", "sits", "on", "the", "mat"],
            ["the", "cat", "sits", "on", "the", "mat"],
        ]
        score = bleu(hyp, refs)
        assert abs(score - 1.0) < 1e-6


class TestCorpusBLEU:
    def test_all_perfect(self):
        hyps = [["hello", "world"], ["good", "morning"]]
        refs = [[["hello", "world"]], [["good", "morning"]]]
        score = corpus_bleu(hyps, refs)
        assert abs(score - 1.0) < 1e-6

    def test_empty(self):
        assert corpus_bleu([], []) == 0.0

    def test_mixed(self):
        hyps = [
            ["hello", "world"],
            ["totally", "different", "words"],
        ]
        refs = [
            [["hello", "world"]],
            [["good", "morning"]],
        ]
        score = corpus_bleu(hyps, refs)
        assert 0.0 < score < 1.0
