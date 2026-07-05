"""测试预处理模块：分词、清洗、语料加载。"""
from src.preprocess import (
    tokenize_zh, tokenize_en, normalize_zh, normalize_en,
    load_parallel_corpus,
)


class TestTokenizeZh:
    def test_basic_sentence(self):
        result = tokenize_zh("今天天气很好")
        # jieba precise mode treats "今天天气" as one token；断言有意义 token 存在。
        # 用 jieba 干净切分的句子来更强地验证分词生效。
        assert "很" in result and "好" in result
        result2 = tokenize_zh("我喜欢苹果")
        assert "我" in result2 and "喜欢" in result2 and "苹果" in result2

    def test_empty_string(self):
        assert tokenize_zh("") == []

    def test_punctuation_kept(self):
        result = tokenize_zh("你好。")
        assert "。" in result or "." in result


class TestTokenizeEn:
    def test_lowercase(self):
        result = tokenize_en("Hello World")
        assert result == ["hello", "world"]

    def test_punctuation_separated(self):
        result = tokenize_en("Hello.")
        assert "hello" in result and "." in result

    def test_empty(self):
        assert tokenize_en("") == []


class TestNormalize:
    def test_normalize_zh_strips_whitespace(self):
        assert normalize_zh("  你好  ") == "你好"

    def test_normalize_en_lowercases(self):
        assert normalize_en("  Hello  ") == "hello"


class TestLoadCorpus:
    def test_load_aligned(self, tmp_path):
        zh_file = tmp_path / "a.zh"
        en_file = tmp_path / "a.en"
        zh_file.write_text("你好\n再见\n", encoding="utf-8")
        en_file.write_text("hello\ngoodbye\n", encoding="utf-8")
        pairs = load_parallel_corpus(str(zh_file), str(en_file))
        assert len(pairs) == 2
        assert pairs[0][0] == ["你好"]
        assert pairs[0][1] == ["hello"]

    def test_load_skips_empty_lines(self, tmp_path):
        zh_file = tmp_path / "a.zh"
        en_file = tmp_path / "a.en"
        zh_file.write_text("你好\n\n再见\n", encoding="utf-8")
        en_file.write_text("hello\n\ngoodbye\n", encoding="utf-8")
        pairs = load_parallel_corpus(str(zh_file), str(en_file))
        assert len(pairs) == 2
