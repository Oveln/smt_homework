#!/usr/bin/env python3
"""在测试集上评测翻译质量（BLEU）。

用法：
    uv run python scripts/evaluate.py --model data/models/zh-en \
                                      --test-zh data/corpus/test.zh \
                                      --test-en data/corpus/test.en
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import corpus_bleu
from src.preprocess import load_parallel_corpus, tokenize_en, tokenize_zh
from src.translator import Translator


def main():
    parser = argparse.ArgumentParser(description="BLEU 评测")
    parser.add_argument("--model", required=True, help="模型目录")
    parser.add_argument("--test-zh", required=True, help="测试集中文")
    parser.add_argument("--test-en", required=True, help="测试集英文（参考）")
    parser.add_argument("--limit", type=int, default=200, help="最多评测多少句")
    args = parser.parse_args()

    print(f"[1/3] 加载模型：{args.model}")
    t = Translator()
    t.load(args.model)

    print(f"[2/3] 加载测试集：{args.test_zh} + {args.test_en}")
    pairs = load_parallel_corpus(args.test_zh, args.test_en)
    if args.limit:
        pairs = pairs[:args.limit]
    print(f"      评测 {len(pairs)} 句")

    hyps, refs = [], []
    for src_tokens, tgt_tokens in pairs:
        src_text = "".join(src_tokens) if t.src_lang == "zh" else " ".join(src_tokens)
        hyp = t.translate(src_text)
        # 把 hyp 重新分词为 tokens
        if t.tgt_lang == "zh":
            hyp_tokens = tokenize_zh(hyp)
        else:
            hyp_tokens = tokenize_en(hyp)
        hyps.append(hyp_tokens)
        refs.append([tgt_tokens])

    print(f"[3/3] 计算 BLEU ...")
    score = corpus_bleu(hyps, refs)
    print(f"\n===== 评测结果 =====")
    print(f"BLEU (corpus, n=4): {score:.4f}")
    print(f"====================")

    # 打印几个样例
    print(f"\n样例（前 5 句）：")
    for i, (src_tokens, tgt_tokens) in enumerate(pairs[:5]):
        src_text = "".join(src_tokens) if t.src_lang == "zh" else " ".join(src_tokens)
        hyp_text = "".join(hyps[i]) if t.tgt_lang == "zh" else " ".join(hyps[i])
        ref_text = "".join(tgt_tokens) if t.tgt_lang == "zh" else " ".join(tgt_tokens)
        print(f"  源:   {src_text}")
        print(f"  参考: {ref_text}")
        print(f"  译文: {hyp_text}")
        print()


if __name__ == "__main__":
    main()
