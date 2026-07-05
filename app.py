#!/usr/bin/env python3
"""中英互译 Web 界面（Flask）。

启动：
    uv run python app.py
访问：http://localhost:8080

注：默认用 8080 端口（macOS 上 5000 常被 AirPlay Receiver 占用）。
可通过环境变量 PORT 修改，如：PORT=5000 uv run python app.py
"""
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.translator import Translator

app = Flask(__name__)

# 全局加载两个方向的模型
MODELS = {}
for name, path in [("zh-en", "data/models/zh-en"),
                   ("en-zh", "data/models/en-zh")]:
    if Path(path).exists():
        t = Translator()
        t.load(path)
        MODELS[name] = t


@app.route("/")
def index():
    has_zh_en = "zh-en" in MODELS
    has_en_zh = "en-zh" in MODELS
    return render_template(
        "index.html",
        has_zh_en=has_zh_en, has_en_zh=has_en_zh
    )


@app.route("/api/translate", methods=["POST"])
def api_translate():
    data = request.get_json()
    text = (data or {}).get("text", "").strip()
    direction = (data or {}).get("direction", "zh-en")
    if not text:
        return jsonify({"error": "请输入文本"}), 400
    if direction not in MODELS:
        return jsonify({"error": f"模型 {direction} 未加载，请先训练"}), 500
    try:
        result = MODELS[direction].translate(text)
    except Exception as e:
        return jsonify({"error": f"翻译失败：{e}"}), 500
    return jsonify({"result": result})


if __name__ == "__main__":
    if not MODELS:
        print("警告：未找到任何模型。请先运行：")
        print("  uv run python scripts/download_corpus.py")
        print("  uv run python scripts/train.py --zh data/corpus/train.zh \\")
        print("         --en data/corpus/train.en --out data/models/zh-en --both")
    print(f"已加载模型：{list(MODELS.keys())}")
    import os
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"访问 http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
