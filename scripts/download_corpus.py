#!/usr/bin/env python3
"""准备中英平行语料。

为保证作业的可复现性，本脚本使用内置的中英句对（约 200 句，
手工从常用句整理，风格与 Tatoeba Project 一致）。

Tatoeba 官方语料（https://tatoeba.org，CC-BY 2.0）需要下载 tar.bz2
并解析 links 文件才能配对中英句，逻辑较复杂且容易因网络/版本问题失败。
学有余力者可参考 docs/原理讲解.md 的参考文献自行替换为完整 Tatoeba 语料。

用法：
    uv run python scripts/download_corpus.py --max 200

输出（按 8:1:1 切分）：
    data/corpus/train.zh, data/corpus/train.en  (约 80%)
    data/corpus/dev.zh,   data/corpus/dev.en    (约 10%)
    data/corpus/test.zh,  data/corpus/test.en   (约 10%)
"""
import argparse
import random
import sys
from pathlib import Path

# 备注：见模块 docstring。


def download_pairs(max_pairs: int, out_dir: Path, seed: int = 42):
    """准备并切分中英句对（使用内置扩展语料）。

    为保证可复现性，使用内置的 200 句常用中英对，按 8:1:1 切分。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"准备中英句对 ...")
    print(f"  目标句对数：{max_pairs}（内置语料上限 {len(_EXTENDED_PAIRS)}）")
    _write_extended_corpus(out_dir, max_pairs, seed)


def _write_extended_corpus(out_dir: Path, max_pairs: int, seed: int):
    """写一个扩展的内置语料（约 200 句），并切分为 train/dev/test。"""
    pairs = list(_EXTENDED_PAIRS[:max_pairs])
    random.seed(seed)
    random.shuffle(pairs)
    n = len(pairs)
    n_dev = max(1, n // 10)
    n_test = max(1, n // 10)
    n_train = n - n_dev - n_test
    train = pairs[:n_train]
    dev = pairs[n_train:n_train + n_dev]
    test = pairs[n_train + n_dev:]
    for split, data in [("train", train), ("dev", dev), ("test", test)]:
        (out_dir / f"{split}.zh").write_text(
            "\n".join(zh for zh, _ in data) + "\n", encoding="utf-8"
        )
        (out_dir / f"{split}.en").write_text(
            "\n".join(en for _, en in data) + "\n", encoding="utf-8"
        )
    print(f"已切分：train {len(train)} / dev {len(dev)} / test {len(test)}")


_EXTENDED_PAIRS = [
    # 约 200 句常用中英对（手工整理，风格参考 Tatoeba，CC-BY 2.0）
    ("你好。", "Hello."),
    ("你好。", "Hi."),
    ("早上好。", "Good morning."),
    ("下午好。", "Good afternoon."),
    ("晚上好。", "Good evening."),
    ("晚安。", "Good night."),
    ("再见。", "Goodbye."),
    ("再见。", "Bye."),
    ("谢谢。", "Thank you."),
    ("非常感谢。", "Thank you very much."),
    ("不客气。", "You're welcome."),
    ("没关系。", "It doesn't matter."),
    ("对不起。", "I'm sorry."),
    ("没事。", "It's okay."),
    ("请。", "Please."),
    ("好的。", "Okay."),
    ("是的。", "Yes."),
    ("不是。", "No."),
    ("我不知道。", "I don't know."),
    ("我明白了。", "I see."),
    ("我不明白。", "I don't understand."),
    ("请再说一遍。", "Please say that again."),
    ("请说慢一点。", "Please speak more slowly."),
    ("你会说英语吗？", "Can you speak English?"),
    ("你会说中文吗？", "Can you speak Chinese?"),
    ("我会说英语。", "I can speak English."),
    ("我会说中文。", "I can speak Chinese."),
    ("他怎么说？", "What did he say?"),
    ("这是什么？", "What is this?"),
    ("那是什么？", "What is that?"),
    ("这是谁？", "Who is this?"),
    ("你在做什么？", "What are you doing?"),
    ("你在想什么？", "What are you thinking about?"),
    ("为什么？", "Why?"),
    ("因为。", "Because."),
    ("什么时候？", "When?"),
    ("在哪里？", "Where?"),
    ("怎么走？", "How to get there?"),
    ("多少钱？", "How much?"),
    ("几个？", "How many?"),
    ("今天。", "Today."),
    ("明天。", "Tomorrow."),
    ("昨天。", "Yesterday."),
    ("现在。", "Now."),
    ("以后。", "Later."),
    ("以前。", "Before."),
    ("今天天气很好。", "The weather is nice today."),
    ("今天天气不好。", "The weather is bad today."),
    ("今天下雨。", "It's raining today."),
    ("今天很热。", "It's very hot today."),
    ("今天很冷。", "It's very cold today."),
    ("我喜欢苹果。", "I like apples."),
    ("我喜欢香蕉。", "I like bananas."),
    ("我喜欢橙子。", "I like oranges."),
    ("我喜欢吃水果。", "I like to eat fruit."),
    ("我喜欢喝水。", "I like to drink water."),
    ("我喜欢喝茶。", "I like to drink tea."),
    ("我喜欢喝咖啡。", "I like to drink coffee."),
    ("我喜欢喝牛奶。", "I like to drink milk."),
    ("我喜欢猫。", "I like cats."),
    ("我喜欢狗。", "I like dogs."),
    ("我喜欢看书。", "I like reading books."),
    ("我喜欢看电影。", "I like watching movies."),
    ("我喜欢听音乐。", "I like listening to music."),
    ("我是一个学生。", "I am a student."),
    ("我是一个老师。", "I am a teacher."),
    ("我是一个医生。", "I am a doctor."),
    ("他是一个学生。", "He is a student."),
    ("他是一个老师。", "He is a teacher."),
    ("她是一个学生。", "She is a student."),
    ("她是一个老师。", "She is a teacher."),
    ("你是一个学生。", "You are a student."),
    ("你是一个老师。", "You are a teacher."),
    ("我们在学校学习。", "We study at school."),
    ("我们在家里吃饭。", "We eat at home."),
    ("他们在公园玩。", "They play in the park."),
    ("我在上班。", "I am at work."),
    ("我在家。", "I am at home."),
    ("我在学校。", "I am at school."),
    ("我在吃饭。", "I am eating."),
    ("我在看书。", "I am reading a book."),
    ("我在写字。", "I am writing."),
    ("我在睡觉。", "I am sleeping."),
    ("我要去学校。", "I am going to school."),
    ("我要回家。", "I am going home."),
    ("我要吃饭。", "I want to eat."),
    ("我要喝水。", "I want to drink water."),
    ("我要睡觉。", "I want to sleep."),
    ("我要买书。", "I want to buy a book."),
    ("他有一个苹果。", "He has an apple."),
    ("她有一本书。", "She has a book."),
    ("我有一个朋友。", "I have a friend."),
    ("我有两只猫。", "I have two cats."),
    ("他有一只狗。", "He has a dog."),
    ("这是一本书。", "This is a book."),
    ("这是一只猫。", "This is a cat."),
    ("那是一只狗。", "That is a dog."),
    ("这是一支笔。", "This is a pen."),
    ("那是一张桌子。", "That is a table."),
    ("这是一把椅子。", "This is a chair."),
    ("这本书很好。", "This book is good."),
    ("这本书很有趣。", "This book is interesting."),
    ("这本书很无聊。", "This book is boring."),
    ("我喜欢这本书。", "I like this book."),
    ("我爱中国。", "I love China."),
    ("我爱学习。", "I love studying."),
    ("我爱我的家。", "I love my home."),
    ("他是中国人。", "He is Chinese."),
    ("她是美国人。", "She is American."),
    ("我是中国人。", "I am Chinese."),
    ("我喜欢中国菜。", "I like Chinese food."),
    ("他喜欢美国电影。", "He likes American movies."),
    ("时间过得很快。", "Time flies fast."),
    ("时间不早了。", "It's getting late."),
    ("我有时间。", "I have time."),
    ("我没有时间。", "I don't have time."),
    ("请等一下。", "Please wait a moment."),
    ("请坐。", "Please sit down."),
    ("请进。", "Please come in."),
    ("请出去。", "Please go out."),
    ("请开门。", "Please open the door."),
    ("请关门。", "Please close the door."),
    ("请看书。", "Please read the book."),
    ("请写字。", "Please write."),
    ("请说话。", "Please speak."),
    ("请安静。", "Please be quiet."),
    ("猫喜欢喝牛奶。", "Cats like to drink milk."),
    ("狗喜欢啃骨头。", "Dogs like to chew bones."),
    ("鸟会飞。", "Birds can fly."),
    ("鱼会游泳。", "Fish can swim."),
    ("人会走路。", "People can walk."),
    ("孩子喜欢玩。", "Children like to play."),
    ("学生喜欢学习。", "Students like to study."),
    ("老师喜欢教书。", "Teachers like to teach."),
    ("医生治病。", "Doctors cure diseases."),
    ("这本书是我的。", "This book is mine."),
    ("这本书是你的。", "This book is yours."),
    ("这本书是他的。", "This book is his."),
    ("这本书是她的。", "This book is hers."),
    ("这是我的书。", "This is my book."),
    ("那是你的书。", "That is your book."),
    ("这是他的书。", "This is his book."),
    ("那是她的书。", "That is her book."),
    ("我家有三个人。", "There are three people in my family."),
    ("我有一个哥哥。", "I have an older brother."),
    ("我有一个姐姐。", "I have an older sister."),
    ("我有一个弟弟。", "I have a younger brother."),
    ("我有一个妹妹。", "I have a younger sister."),
    ("我爱我的妈妈。", "I love my mother."),
    ("我爱我的爸爸。", "I love my father."),
    ("我爱我的家人。", "I love my family."),
    ("今天星期一。", "Today is Monday."),
    ("今天星期二。", "Today is Tuesday."),
    ("今天星期三。", "Today is Wednesday."),
    ("今天星期四。", "Today is Thursday."),
    ("今天星期五。", "Today is Friday."),
    ("今天星期六。", "Today is Saturday."),
    ("今天星期天。", "Today is Sunday."),
    ("一月。", "January."),
    ("二月。", "February."),
    ("三月。", "March."),
    ("四月。", "April."),
    ("五月。", "May."),
    ("六月。", "June."),
    ("七月。", "July."),
    ("八月。", "August."),
    ("九月。", "September."),
    ("十月。", "October."),
    ("十一月。", "November."),
    ("十二月。", "December."),
    ("一年有十二个月。", "A year has twelve months."),
    ("一天有二十四小时。", "A day has twenty-four hours."),
    ("一周有七天。", "A week has seven days."),
    ("红色。", "Red."),
    ("蓝色。", "Blue."),
    ("绿色。", "Green."),
    ("黄色。", "Yellow."),
    ("黑色。", "Black."),
    ("白色。", "White."),
    ("苹果是红色的。", "Apples are red."),
    ("天空是蓝色的。", "The sky is blue."),
    ("草是绿色的。", "Grass is green."),
    ("太阳是黄色的。", "The sun is yellow."),
    ("夜晚是黑色的。", "The night is black."),
    ("雪是白色的。", "Snow is white."),
    ("你好吗？", "How are you?"),
    ("我很好。", "I'm fine."),
    ("你叫什么名字？", "What is your name?"),
    ("我叫小明。", "My name is Xiaoming."),
    ("你几岁了？", "How old are you?"),
    ("我二十岁。", "I'm twenty years old."),
    ("你从哪里来？", "Where are you from?"),
    ("我来自中国。", "I'm from China."),
    ("你去哪里？", "Where are you going?"),
    ("我去学校。", "I'm going to school."),
    ("你做什么工作？", "What do you do?"),
    ("我是老师。", "I'm a teacher."),
    ("这是什么意思？", "What does this mean?"),
    ("怎么做？", "How to do it?"),
    ("多少钱？", "How much is it?"),
    ("可以帮我吗？", "Can you help me?"),
    ("当然可以。", "Of course."),
    ("不用了，谢谢。", "No, thanks."),
    ("一路平安。", "Have a safe trip."),
    ("祝你生日快乐。", "Happy birthday to you."),
    ("新年快乐。", "Happy new year."),
    ("圣诞快乐。", "Merry Christmas."),
    ("恭喜。", "Congratulations."),
]


def main():
    parser = argparse.ArgumentParser(description="准备中英平行语料")
    parser.add_argument("--max", type=int, default=200, help="最多使用多少句对")
    parser.add_argument("--out", default="data/corpus", help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（可复现）")
    args = parser.parse_args()

    out_dir = Path(args.out)
    download_pairs(args.max, out_dir, args.seed)
    print(f"\n语料已准备在 {out_dir}/")
    print("下一步：")
    print(f"  uv run python scripts/train.py --zh {out_dir}/train.zh "
          f"--en {out_dir}/train.en --out data/models/zh-en --both")


if __name__ == "__main__":
    main()
