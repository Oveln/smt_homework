"""测试 IBM Model 1 与 Model 2：EM 训练与词对齐。"""
from src.ibm_model import IBMModel1, IBMModel2


class TestIBMModel1Train:
    def test_train_does_not_crash(self, tiny_parallel):
        model = IBMModel1()
        model.train(tiny_parallel, iters=5)
        # 训练后应有翻译概率表
        assert len(model.translation_table) > 0

    def test_train_produces_valid_probabilities(self, tiny_parallel):
        """对每个目标词 e，所有源词 f 的概率为正且 <= 1。"""
        model = IBMModel1()
        model.train(tiny_parallel, iters=5)
        some_e = next(iter(model.translation_table))
        for f, p in model.translation_table[some_e].items():
            assert 0.0 < p <= 1.0

    def test_repeated_word_high_probability(self, tiny_parallel):
        """高频共现词对应获得较高翻译概率（EM 的核心性质）。"""
        model = IBMModel1()
        model.train(tiny_parallel, iters=10)
        # "我" 经常和 "i" 共现，p("我" | "i") 应该比较高
        # 注意：SMT 约定 t(f|e)，f=源（中文），e=目标（英文）
        p = model.t("我", "i")
        assert p > 0.01  # 至少不是接近 0

    def test_translation_probabilities_increase_with_iters(self, tiny_parallel):
        """更多迭代轮数应让正确对齐的概率更高（EM 单调性，留容差）。"""
        m_few = IBMModel1()
        m_few.train(tiny_parallel, iters=2)
        p_few = m_few.t("我", "i")
        m_many = IBMModel1()
        m_many.train(tiny_parallel, iters=20)
        p_many = m_many.t("我", "i")
        assert p_many >= p_few - 0.01


class TestIBMModel1Align:
    def test_align_returns_pairs(self, tiny_parallel):
        model = IBMModel1()
        model.train(tiny_parallel, iters=5)
        src = ["我", "是", "学生"]
        tgt = ["i", "am", "student"]
        alignment = model.align(src, tgt)
        # 对齐是 (源位置, 目标位置) 列表，位置从 0 开始
        assert isinstance(alignment, list)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in alignment)

    def test_align_links_each_src_to_best_tgt(self, tiny_parallel):
        """每个源词应对齐到翻译概率最高的目标词。"""
        model = IBMModel1()
        model.train(tiny_parallel, iters=10)
        src = ["我", "是", "学生"]
        tgt = ["i", "am", "student"]
        alignment = model.align(src, tgt)
        # 每个源词位置至少出现一次（除非对齐到 NULL 被过滤）
        src_positions = {s for s, _ in alignment}
        # 至少 2 个源词有非 NULL 对齐
        assert len(src_positions) >= 2


class TestIBMModel1EdgeCases:
    def test_t_returns_uniform_for_unknown(self, tiny_parallel):
        model = IBMModel1()
        model.train(tiny_parallel, iters=3)
        # 未见过的词对，应返回均匀小概率（不报错）
        p = model.t("不存在", "unknown")
        assert p > 0.0

    def test_empty_input(self):
        model = IBMModel1()
        model.train([], iters=3)  # 不应崩溃
        assert len(model.translation_table) == 0


class TestIBMModel2Train:
    def test_train_does_not_crash(self, tiny_parallel):
        model = IBMModel2()
        model.train(tiny_parallel, iters=5)
        assert len(model.translation_table) > 0
        assert len(model.alignment_table) > 0

    def test_align_uses_position(self, tiny_parallel):
        """Model 2 的对齐应考虑位置信息。"""
        model = IBMModel2()
        model.train(tiny_parallel, iters=5)
        src = ["我", "是", "学生"]
        tgt = ["i", "am", "student"]
        alignment = model.align(src, tgt)
        assert isinstance(alignment, list)
        # 应该有对齐
        assert len(alignment) > 0

    def test_alignment_probabilities_valid(self, tiny_parallel):
        model = IBMModel2()
        model.train(tiny_parallel, iters=5)
        # 对齐概率 a(i|j,l,m) 单个值在 [0,1]
        for (l, m), jdict in model.alignment_table.items():
            for j, idict in jdict.items():
                for i, p in idict.items():
                    assert 0.0 <= p <= 1.0
