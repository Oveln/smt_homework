#!/usr/bin/env python3
"""中英互译命令行工具。

用法：
    # 交互模式（REPL）
    uv run python translate.py -i --model data/models/zh-en

    # 单句翻译
    uv run python translate.py -m data/models/zh-en -t "今天天气很好"

    # 批量翻译（文件）
    uv run python translate.py -m data/models/zh-en -f input.txt -o output.txt
"""
import argparse
import sys
from pathlib import Path

from src.translator import Translator


def cmd_interactive(translator: Translator):
    """交互式翻译 REPL。"""
    src_name = {"zh": "中文", "en": "英文"}[translator.src_lang]
    tgt_name = {"zh": "中文", "en": "英文"}[translator.tgt_lang]
    print(f"=== 中英互译系统（{src_name} → {tgt_name}）===")
    print(f"输入要翻译的句子，输入 quit 或 Ctrl+C 退出。\n")
    while True:
        try:
            text = input(f"{src_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if text.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        if not text:
            continue
        result = translator.translate(text)
        print(f"{tgt_name}> {result}\n")


def cmd_single(translator: Translator, text: str):
    result = translator.translate(text)
    print(result)


def cmd_batch(translator: Translator, in_path: str, out_path: str):
    lines = Path(in_path).read_text(encoding="utf-8").splitlines()
    out_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            out_lines.append("")
            continue
        result = translator.translate(line)
        out_lines.append(result)
    Path(out_path).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"已翻译 {len([l for l in lines if l.strip()])} 句 → {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="中英互译命令行工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("-m", "--model", default="data/models/zh-en",
                        help="模型目录（默认 data/models/zh-en）")
    parser.add_argument("-t", "--text", help="翻译单句")
    parser.add_argument("-f", "--file", help="批量翻译输入文件")
    parser.add_argument("-o", "--output", help="批量翻译输出文件")
    parser.add_argument("-i", "--interactive", action="store_true",
                        help="交互模式")
    args = parser.parse_args()

    if not Path(args.model).exists():
        print(f"错误：模型目录不存在：{args.model}")
        print("请先运行：uv run python scripts/train.py")
        sys.exit(1)

    translator = Translator()
    translator.load(args.model)

    if args.interactive:
        cmd_interactive(translator)
    elif args.text:
        cmd_single(translator, args.text)
    elif args.file:
        if not args.output:
            print("批量翻译需要指定 -o 输出文件")
            sys.exit(1)
        cmd_batch(translator, args.file, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
