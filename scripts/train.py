#!/usr/bin/env python3
"""训练管道：语料 → IBM 模型 → 短语表 → 语言模型 → 保存。

用法：
    uv run python scripts/train.py --zh data/corpus/sample.zh \
                                   --en data/corpus/sample.en \
                                   --out data/models/zh-en \
                                   --iters 10

支持双向训练（同时训 zh→en 和 en→zh）：
    --both
"""
import argparse
import sys
from pathlib import Path

# 让脚本能 import src
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocess import load_parallel_corpus
from src.translator import Translator


def main():
    parser = argparse.ArgumentParser(description="训练中英 SMT 翻译模型")
    parser.add_argument("--zh", required=True, help="中文语料路径（每行一句）")
    parser.add_argument("--en", required=True, help="英文语料路径（每行一句）")
    parser.add_argument("--out", required=True, help="模型输出目录")
    parser.add_argument("--iters", type=int, default=10, help="IBM EM 迭代轮数")
    parser.add_argument("--lm-n", type=int, default=3, help="语言模型 n-gram 阶数")
    parser.add_argument("--max-len", type=int, default=50, help="最大句长（词数）")
    parser.add_argument("--both", action="store_true", help="同时训练双向模型")
    args = parser.parse_args()

    print(f"[1/4] 加载语料：{args.zh} + {args.en}")
    pairs = load_parallel_corpus(args.zh, args.en, max_len=args.max_len)
    print(f"      共 {len(pairs)} 句对")
    if not pairs:
        print("错误：语料为空，请先运行 scripts/make_sample_corpus.py 或 download_corpus.py")
        sys.exit(1)

    # 训练 zh → en
    print(f"\n[2/4] 训练 zh → en 模型（IBM iters={args.iters}, LM n={args.lm_n}）")
    t_zh_en = Translator(src_lang="zh", tgt_lang="en")
    t_zh_en.train_from_pairs(pairs, ibm_iters=args.iters, lm_n=args.lm_n)
    out_zh_en = Path(args.out)
    t_zh_en.save(str(out_zh_en))
    print(f"      已保存到 {out_zh_en}")

    # 试翻一句（用第一句训练样本）
    sample_src = pairs[0][0]
    sample_src_text = "".join(sample_src)  # 中文：tokens 直接拼接还原
    sample_tgt = t_zh_en.translate(sample_src_text)
    print(f"      样例：{sample_src_text} → {sample_tgt}")

    if args.both:
        print(f"\n[3/4] 训练 en → zh 模型（反向）")
        reverse_pairs = [(en, zh) for zh, en in pairs]
        t_en_zh = Translator(src_lang="en", tgt_lang="zh")
        t_en_zh.train_from_pairs(reverse_pairs, ibm_iters=args.iters, lm_n=args.lm_n)
        out_en_zh = Path(args.out).parent / "en-zh"
        t_en_zh.save(str(out_en_zh))
        print(f"      已保存到 {out_en_zh}")
    else:
        print("\n[3/4] 跳过反向训练（未指定 --both）")

    print("\n[4/4] 完成！可用以下命令测试：")
    print(f"  uv run python translate.py -m {out_zh_en} -t '今天天气很好'")
    if args.both:
        print(f"  uv run python translate.py -m {out_en_zh} -t 'the weather is nice today'")


if __name__ == "__main__":
    main()
