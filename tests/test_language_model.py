"""测试 n-gram 语言模型与 Kneser-Ney 平滑。"""
import pytest
from src.language_model import NGramLM


@pytest.fixture
def lm_corpus():
    # 每句已分词，会被 LM 加上 <s>/</s>
    return [
        ["i", "like", "apples"],
        ["i", "like", "bananas"],
        ["he", "likes", "apples"],
        ["she", "likes", "bananas"],
        ["i", "am", "a", "student"],
        ["he", "is", "a", "teacher"],
    ]


class TestNGramLMTrain:
    def test_train_does_not_crash(self, lm_corpus):
        lm = NGramLM(n=3)
        lm.train(lm_corpus)
        assert lm.trained

    def test_known_sequence_higher_than_random(self, lm_corpus):
        lm = NGramLM(n=3)
        lm.train(lm_corpus)
        # 训练语料中出现的句子应有较高（负较小）对数概率
        good = lm.log_prob(["i", "like", "apples"])
        # 乱序的句子概率应更低
        bad = lm.log_prob(["apples", "i", "like"])
        assert good > bad

    def test_unigram_frequent_word(self, lm_corpus):
        lm = NGramLM(n=2)
        lm.train(lm_corpus)
        # "i" 出现多次，p(i | <s>) 应较高
        p = lm.log_prob_word("i", ["<s>"])
        assert p > -5.0  # 至少不是极低


class TestSmoothing:
    def test_unseen_word_returns_finite(self, lm_corpus):
        """未见过的词不应返回 -inf（KN 平滑保证）。"""
        lm = NGramLM(n=3)
        lm.train(lm_corpus)
        # 完全没见过的句子
        p = lm.log_prob(["xyz", "abc", "def"])
        assert p != float("-inf")
        assert p < 0  # 但应该是负数（概率 < 1）

    def test_unigram_continuation(self, lm_corpus):
        """KN 的 continuation probability 让模型能正常打分。"""
        lm = NGramLM(n=2, discount=0.75)
        lm.train(lm_corpus)
        # 至少能正常打分
        p1 = lm.log_prob_word("i", [])
        assert p1 < 0


class TestSaveLoad:
    def test_save_and_load(self, lm_corpus, tmp_path):
        lm = NGramLM(n=3)
        lm.train(lm_corpus)
        path = tmp_path / "lm.json"
        lm.save(str(path))
        lm2 = NGramLM(n=3)
        lm2.load(str(path))
        # 加载后打分应一致
        s1 = lm.log_prob(["i", "like", "apples"])
        s2 = lm2.log_prob(["i", "like", "apples"])
        assert abs(s1 - s2) < 1e-9
