"""pytest 共享 fixture：提供小型中英平行语料供所有测试模块使用。"""
import pytest

# 极小的中英句对，用于单元测试（不依赖外部文件，纯内存）
TINY_ZH_EN = [
    (["你好"], ["hello"]),
    (["再见"], ["goodbye"]),
    (["谢谢"], ["thank", "you"]),
    (["今天", "天气", "很好"], ["today", "weather", "is", "good"]),
    (["今天", "天气", "不错"], ["today", "weather", "is", "nice"]),
    (["我", "喜欢", "苹果"], ["i", "like", "apples"]),
    (["我", "喜欢", "香蕉"], ["i", "like", "bananas"]),
    (["他", "是", "老师"], ["he", "is", "teacher"]),
    (["她", "是", "学生"], ["she", "is", "student"]),
    (["我", "是", "学生"], ["i", "am", "student"]),
    (["你", "是", "老师"], ["you", "are", "teacher"]),
    (["这", "是", "书"], ["this", "is", "book"]),
]


@pytest.fixture
def tiny_parallel():
    """返回极小中英平行语料（已分词）。"""
    return [(zh, en) for zh, en in TINY_ZH_EN]
