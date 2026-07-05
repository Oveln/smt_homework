"""测试高层 Translator API。"""
import pytest
from src.translator import Translator


@pytest.fixture
def trained_translator(tiny_parallel):
    t = Translator(src_lang="zh", tgt_lang="en")
    t.train_from_pairs(tiny_parallel, ibm_iters=8, lm_n=2)
    return t


class TestTranslator:
    def test_translate_returns_string(self, trained_translator):
        result = trained_translator.translate("我是学生")
        assert isinstance(result, str)

    def test_translate_known_sentence(self, trained_translator):
        """训练过的句子应能翻译出合理结果（至少非空）。"""
        result = trained_translator.translate("我是学生")
        assert len(result.strip()) > 0

    def test_translate_unknown_no_crash(self, trained_translator):
        result = trained_translator.translate("一个完全没见过的句子xyz")
        assert isinstance(result, str)  # 不崩溃即可

    def test_save_and_load(self, trained_translator, tmp_path):
        trained_translator.save(str(tmp_path / "model"))
        t2 = Translator(src_lang="zh", tgt_lang="en")
        t2.load(str(tmp_path / "model"))
        r1 = trained_translator.translate("我是学生")
        r2 = t2.translate("我是学生")
        assert r1 == r2


class TestTranslatorEnToZh:
    def test_reverse_direction(self, tiny_parallel):
        """反向翻译：英文 → 中文。"""
        # 反转语料
        pairs = [(en, zh) for zh, en in tiny_parallel]
        t = Translator(src_lang="en", tgt_lang="zh")
        t.train_from_pairs(pairs, ibm_iters=8, lm_n=2)
        result = t.translate("i am student")
        assert isinstance(result, str)
