#!/usr/bin/env python3
"""生成内置小语料，用于离线测试与演示。

数据来源：手工整理的日常常用中英句对（风格参考 Tatoeba Project，CC-BY 2.0）。
本脚本把句对写入 data/corpus/sample.zh 与 sample.en，每行一句，行行对齐。
"""
from pathlib import Path

# 中英句对（中文, 英文）。均来自日常常用句，用于演示算法。
SAMPLE_PAIRS = [
    ("你好。", "Hello."),
    ("你好。", "Hi."),
    ("再见。", "Goodbye."),
    ("谢谢。", "Thank you."),
    ("不客气。", "You're welcome."),
    ("对不起。", "I'm sorry."),
    ("没关系。", "It doesn't matter."),
    ("今天天气很好。", "The weather is nice today."),
    ("今天天气不错。", "Today's weather is good."),
    ("我喜欢吃苹果。", "I like to eat apples."),
    ("我喜欢吃香蕉。", "I like to eat bananas."),
    ("他是一个老师。", "He is a teacher."),
    ("她是一个学生。", "She is a student."),
    ("我是一个学生。", "I am a student."),
    ("你是一个老师。", "You are a teacher."),
    ("这本书很有趣。", "This book is very interesting."),
    ("这本书很无聊。", "This book is very boring."),
    ("我喜欢这本书。", "I like this book."),
    ("他会说英语。", "He can speak English."),
    ("她会说中文。", "She can speak Chinese."),
    ("你会说英语吗？", "Can you speak English?"),
    ("你会说中文吗？", "Can you speak Chinese?"),
    ("我是一个人。", "I am a person."),
    ("这是什么？", "What is this?"),
    ("那是什么？", "What is that?"),
    ("这是一本书。", "This is a book."),
    ("那是一支笔。", "That is a pen."),
    ("我有一个苹果。", "I have an apple."),
    ("他有一本书。", "He has a book."),
    ("她有两只猫。", "She has two cats."),
    ("猫喜欢喝牛奶。", "Cats like to drink milk."),
    ("狗喜欢啃骨头。", "Dogs like to chew bones."),
    ("我喜欢喝咖啡。", "I like to drink coffee."),
    ("他喜欢喝茶。", "He likes to drink tea."),
    ("我们在学校学习。", "We study at school."),
    ("他们在家里吃饭。", "They eat at home."),
    ("我要去学校。", "I am going to school."),
    ("我要回家了。", "I am going home."),
    ("时间过得很快。", "Time flies fast."),
    ("这是一只猫。", "This is a cat."),
    ("那是一只狗。", "That is a dog."),
    ("天气很好。", "The weather is good."),
    ("天气很差。", "The weather is bad."),
    ("我爱学习。", "I love studying."),
    ("我爱中国。", "I love China."),
    ("他是中国人。", "He is Chinese."),
    ("她是美国人。", "She is American."),
    ("我喜欢中国菜。", "I like Chinese food."),
    ("他喜欢美国电影。", "He likes American movies."),
    ("这本书是我的。", "This book is mine."),
]


def main():
    out_dir = Path(__file__).resolve().parent.parent / "data" / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    zh_path = out_dir / "sample.zh"
    en_path = out_dir / "sample.en"
    with open(zh_path, "w", encoding="utf-8") as fz, \
         open(en_path, "w", encoding="utf-8") as fe:
        for zh, en in SAMPLE_PAIRS:
            fz.write(zh + "\n")
            fe.write(en + "\n")
    print(f"已生成 {len(SAMPLE_PAIRS)} 句对：")
    print(f"  {zh_path}")
    print(f"  {en_path}")


if __name__ == "__main__":
    main()
