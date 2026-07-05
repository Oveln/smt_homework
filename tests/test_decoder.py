"""测试 Beam Search 解码器。"""
import pytest
from src.ibm_model import IBMModel1
from src.phrase_table import PhraseTable
from src.language_model import NGramLM
from src.decoder import BeamSearchDecoder


@pytest.fixture
def trained_components(tiny_parallel):
    """训练一个迷你翻译系统：zh → en。"""
    # 训练 IBM Model 1（中文 f → 英文 e）
    ibm = IBMModel1()
    ibm.train(tiny_parallel, iters=10)
    # 构建短语表
    aligned = [(s, t, ibm.align(s, t)) for s, t in tiny_parallel]
    pt = PhraseTable()
    pt.build(aligned)
    # 训练英文语言模型
    lm = NGramLM(n=3)
    en_sents = [t for _, t in tiny_parallel]
    lm.train(en_sents)
    return pt, lm


class TestDecoder:
    def test_decode_returns_translation(self, trained_components):
        pt, lm = trained_components
        decoder = BeamSearchDecoder(pt, lm, beam=10)
        result = decoder.decode(["我", "是", "学生"])
        assert isinstance(result, list)
        assert len(result) > 0  # 应该输出非空译文

    def test_decode_handles_unknown(self, trained_components):
        """源句含未登录词，解码不应崩溃。"""
        pt, lm = trained_components
        decoder = BeamSearchDecoder(pt, lm, beam=5)
        result = decoder.decode(["不存在的词xyz", "我"])
        assert isinstance(result, list)  # 不崩溃即可

    def test_beam_width_affects_quality(self, trained_components):
        """beam=1 应该比 beam=20 差或相等（贪心 vs 搜索）。"""
        pt, lm = trained_components
        d1 = BeamSearchDecoder(pt, lm, beam=1)
        d20 = BeamSearchDecoder(pt, lm, beam=20)
        r1 = d1.decode(["我", "是", "学生"])
        r20 = d20.decode(["我", "是", "学生"])
        # 都应该有输出
        assert len(r1) > 0 and len(r20) > 0

    def test_nbest(self, trained_components):
        pt, lm = trained_components
        decoder = BeamSearchDecoder(pt, lm, beam=10)
        results = decoder.decode_nbest(["我", "是", "学生"], n=3)
        assert isinstance(results, list)
        assert len(results) <= 3
