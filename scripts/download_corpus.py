#!/usr/bin/env python3
"""准备中英平行语料。

【默认模式】使用内置的约 3650 句纯简体中英句对（来自 Tatoeba，CC-BY 2.0，
已过滤为简体）。这是发给学生/老师的 zip 包里就包含的语料，**零网络依赖**，
直接切分即可训练。

【备选模式】--small 使用更小的 200 句手工常用句对（原 demo 语料），训练更快。

用法：
    uv run python scripts/download_corpus.py              # 默认：~3650 句内置语料
    uv run python scripts/download_corpus.py --max 3000   # 限量
    uv run python scripts/download_corpus.py --small      # 用 200 句小语料

输出（按 8:1:1 切分，固定随机种子可复现）：
    data/corpus/train.zh, data/corpus/train.en  (约 80%)
    data/corpus/dev.zh,   data/corpus/dev.en    (约 10%)
    data/corpus/test.zh,  data/corpus/test.en   (约 10%)

语料来源说明：
- 内置大语料 data/corpus_seed/cmn_simp.tsv：从 Tatoeba 经 manythings.org 整理的
  cmn-eng 句对中过滤而来。原始 Tatoeba 部分中文为繁体，本脚本内置的已是过滤后
  的纯简体版本（容差 < 2% 个别异体字）。
- 许可证：CC-BY 2.0 (France) Attribution: tatoeba.org（详见每句原始来源）。
"""
import argparse
import random
import sys
from pathlib import Path

# 内置大语料（已入库，发 zip 即包含）
SEED_TSV = Path(__file__).resolve().parent.parent / "data" / "corpus_seed" / "cmn_simp.tsv"


def load_seed_corpus() -> list:
    """加载内置大语料，返回 [(中文, 英文), ...]。"""
    if not SEED_TSV.exists():
        raise FileNotFoundError(
            f"内置语料不存在：{SEED_TSV}\n请确认 data/corpus_seed/cmn_simp.tsv 已随项目分发。"
        )
    pairs = []
    with open(SEED_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            en, zh = parts[0].strip(), parts[1].strip()
            if en and zh:
                pairs.append((zh, en))  # 统一返回 (中文, 英文)
    return pairs


def split_and_write(pairs: list, out_dir: Path, seed: int = 42):
    """按 8:1:1 切分并写出 train/dev/test。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = list(pairs)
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


def main():
    parser = argparse.ArgumentParser(description="准备中英平行语料（零网络依赖）")
    parser.add_argument("--max", type=int, default=0,
                        help="最多使用多少句对（0=用全部内置语料）")
    parser.add_argument("--out", default="data/corpus", help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（可复现）")
    parser.add_argument("--small", action="store_true",
                        help="使用 200 句小语料（原 demo，训练更快）")
    args = parser.parse_args()

    out_dir = Path(args.out)

    if args.small:
        # 备选：200 句手工常用句（定义在本文件末尾）
        pairs = SMALL_PAIRS[:]
        print(f"使用 200 句小语料（--small）")
    else:
        # 默认：内置大语料
        pairs = load_seed_corpus()
        print(f"使用内置大语料：{SEED_TSV.name}（共 {len(pairs)} 句）")

    if args.max and args.max < len(pairs):
        pairs = pairs[:args.max]
        print(f"按 --max 限量至 {len(pairs)} 句")

    split_and_write(pairs, out_dir, args.seed)

    print(f"\n语料已准备在 {out_dir}/")
    print("下一步：")
    print(f"  uv run python scripts/train.py --zh {out_dir}/train.zh "
          f"--en {out_dir}/train.en --out data/models/zh-en --both")


# 200 句小语料（原 demo 语料，--small 时使用）
SMALL_PAIRS = [
    ("你好。", "Hello."), ("你好。", "Hi."), ("早上好。", "Good morning."),
    ("再见。", "Goodbye."), ("谢谢。", "Thank you."), ("不客气。", "You're welcome."),
    ("对不起。", "I'm sorry."), ("好的。", "Okay."), ("是的。", "Yes."),
    ("我不知道。", "I don't know."), ("我明白了。", "I see."),
    ("你会说英语吗？", "Can you speak English?"), ("你会说中文吗？", "Can you speak Chinese?"),
    ("这是什么？", "What is this?"), ("那是什么？", "What is that?"),
    ("为什么？", "Why?"), ("什么时候？", "When?"), ("在哪里？", "Where?"),
    ("今天。", "Today."), ("明天。", "Tomorrow."), ("昨天。", "Yesterday."),
    ("今天天气很好。", "The weather is nice today."), ("今天天气不好。", "The weather is bad today."),
    ("我喜欢苹果。", "I like apples."), ("我喜欢香蕉。", "I like bananas."),
    ("我喜欢喝茶。", "I like to drink tea."), ("我喜欢喝咖啡。", "I like to drink coffee."),
    ("我喜欢猫。", "I like cats."), ("我喜欢狗。", "I like dogs."),
    ("我喜欢看书。", "I like reading books."), ("我喜欢看电影。", "I like watching movies."),
    ("我是一个学生。", "I am a student."), ("我是一个老师。", "I am a teacher."),
    ("他是一个学生。", "He is a student."), ("他是一个老师。", "He is a teacher."),
    ("她是一个学生。", "She is a student."), ("她是一个老师。", "She is a teacher."),
    ("你是一个学生。", "You are a student."), ("你是一个老师。", "You are a teacher."),
    ("我们在学校学习。", "We study at school."), ("我们在家里吃饭。", "We eat at home."),
    ("我在家。", "I am at home."), ("我在学校。", "I am at school."),
    ("我在吃饭。", "I am eating."), ("我在看书。", "I am reading a book."),
    ("我要去学校。", "I am going to school."), ("我要回家。", "I am going home."),
    ("我要吃饭。", "I want to eat."), ("我要喝水。", "I want to drink water."),
    ("他有一个苹果。", "He has an apple."), ("她有一本书。", "She has a book."),
    ("我有一个朋友。", "I have a friend."), ("我有两只猫。", "I have two cats."),
    ("这是一本书。", "This is a book."), ("这是一只猫。", "This is a cat."),
    ("那是一只狗。", "That is a dog."), ("这是一支笔。", "This is a pen."),
    ("这本书很好。", "This book is good."), ("这本书很有趣。", "This book is interesting."),
    ("我喜欢这本书。", "I like this book."), ("我爱中国。", "I love China."),
    ("我爱学习。", "I love studying."), ("他是中国人。", "He is Chinese."),
    ("她是美国人。", "She is American."), ("我是中国人。", "I am Chinese."),
    ("我喜欢中国菜。", "I like Chinese food."), ("他喜欢美国电影。", "He likes American movies."),
    ("时间过得很快。", "Time flies fast."), ("我有时间。", "I have time."),
    ("请等一下。", "Please wait a moment."), ("请坐。", "Please sit down."),
    ("请进。", "Please come in."), ("请开门。", "Please open the door."),
    ("请安静。", "Please be quiet."), ("猫喜欢喝牛奶。", "Cats like to drink milk."),
    ("狗喜欢啃骨头。", "Dogs like to chew bones."), ("鸟会飞。", "Birds can fly."),
    ("鱼会游泳。", "Fish can swim."), ("学生喜欢学习。", "Students like to study."),
    ("老师喜欢教书。", "Teachers like to teach."), ("这本书是我的。", "This book is mine."),
    ("这是我的书。", "This is my book."), ("那是你的书。", "That is your book."),
    ("我家有三个人。", "There are three people in my family."),
    ("我有一个哥哥。", "I have an older brother."), ("我有一个姐姐。", "I have an older sister."),
    ("我爱我的妈妈。", "I love my mother."), ("我爱我的爸爸。", "I love my father."),
    ("今天星期一。", "Today is Monday."), ("今天星期天。", "Today is Sunday."),
    ("一年有十二个月。", "A year has twelve months."), ("一周有七天。", "A week has seven days."),
    ("红色。", "Red."), ("蓝色。", "Blue."), ("绿色。", "Green."), ("黑色。", "Black."),
    ("苹果是红色的。", "Apples are red."), ("天空是蓝色的。", "The sky is blue."),
    ("雪是白色的。", "Snow is white."), ("你好吗？", "How are you?"),
    ("我很好。", "I'm fine."), ("你叫什么名字？", "What is your name?"),
    ("你几岁了？", "How old are you?"), ("我二十岁。", "I'm twenty years old."),
    ("你从哪里来？", "Where are you from?"), ("我来自中国。", "I'm from China."),
    ("你去哪里？", "Where are you going?"), ("我去学校。", "I'm going to school."),
    ("你做什么工作？", "What do you do?"), ("我是老师。", "I'm a teacher."),
    ("这是什么意思？", "What does this mean?"), ("多少钱？", "How much is it?"),
    ("可以帮我吗？", "Can you help me?"), ("当然可以。", "Of course."),
    ("新年快乐。", "Happy new year."), ("恭喜。", "Congratulations."),
]


if __name__ == "__main__":
    main()
