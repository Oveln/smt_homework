# 中英统计机器翻译系统

> 自然语言处理课程作业 | 纯 Python 从零实现 SMT 全流程 | 一键复现

一个用**统计机器翻译（SMT）**实现中英互译的程序，覆盖了 NLP 课程的核心知识点：
**词对齐（IBM Model 1/2 + EM）、短语表抽取、n-gram 语言模型 + Kneser-Ney 平滑、
Beam Search 解码、BLEU 评测**。

## ✨ 特性

- 🔬 **覆盖 NLP 核心**：分词、词对齐、短语表、语言模型、解码、评测一应俱全
- 🐍 **纯 Python 从零实现**：无 GIZA++/Moses/KenLM，所有算法手写
- 🚀 **一键复现**：uv 管理环境，CPU 几秒钟训练完
- 🖥️ **三种交互**：命令行（CLI 交互/单句/批量）、Web 界面
- 📚 **完整文档**：设计文档、原理讲解、实验报告

## 📦 5 步快速复现

需要预先安装 [uv](https://docs.astral.sh/uv/)（Python 包管理器）：

```bash
# macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
# 或：pip install uv
```

然后：

```bash
# 1. 克隆项目并进入
cd 自然语言处理

# 2. 安装依赖（uv 自动创建虚拟环境）
uv sync

# 3. 准备语料（内置约 3650 句，来自 Tatoeba，瞬间完成）
uv run python scripts/download_corpus.py

# 4. 训练模型（双向，约 2 秒）
uv run python scripts/train.py --zh data/corpus/train.zh \
                               --en data/corpus/train.en \
                               --out data/models/zh-en --both

# 5a. 使用：命令行交互
uv run python translate.py -i -m data/models/zh-en

# 5b. 使用：Web 界面
uv run python app.py
# 浏览器访问 http://localhost:8080
```

## 🎯 使用方式

### 命令行（CLI）

```bash
# 交互模式（推荐体验）
uv run python translate.py -i -m data/models/zh-en
# 输入句子回车翻译，输入 quit 退出

# 单句翻译
uv run python translate.py -m data/models/zh-en -t "今天天气很好"

# 批量翻译（输入 txt，输出 txt）
uv run python translate.py -m data/models/zh-en -f input.txt -o output.txt

# 反向：英文 → 中文
uv run python translate.py -i -m data/models/en-zh
```

### Web 界面

```bash
uv run python app.py
```
浏览器访问 http://localhost:8080 （默认端口，可用 `PORT=5000 uv run python app.py` 修改），
支持中英双向翻译。

> 注：默认用 8080 端口，因为 macOS 上 5000 常被系统的 AirPlay Receiver 占用。

### 评测

```bash
uv run python scripts/evaluate.py --model data/models/zh-en \
                                  --test-zh data/corpus/test.zh \
                                  --test-en data/corpus/test.en
```

### 运行单元测试

```bash
uv run pytest -v
```

## 📁 项目结构

```
自然语言处理/
├── README.md                # 本文件
├── pyproject.toml           # uv 项目配置（依赖）
├── translate.py             # CLI 入口（交互/单句/批量）
├── app.py                   # Flask Web 入口
├── src/                     # 核心算法模块
│   ├── preprocess.py        # 分词（jieba + regex）
│   ├── ibm_model.py         # IBM Model 1/2 + EM
│   ├── phrase_table.py      # 短语表抽取
│   ├── language_model.py    # n-gram + Kneser-Ney
│   ├── decoder.py           # Beam Search 解码
│   ├── evaluator.py         # BLEU 评测
│   └── translator.py        # 高层 API（train/save/load/translate）
├── scripts/                 # 训练/评测脚本
│   ├── download_corpus.py   # 语料准备（内置约 3650 句 Tatoeba 语料）
│   ├── make_sample_corpus.py# 极小语料（50 句，快速测试）
│   ├── train.py             # 训练管道
│   └── evaluate.py          # BLEU 评测
├── tests/                   # 单元测试（每个模块）
├── templates/、static/      # Web 界面
├── docs/                    # 文档
│   ├── 设计文档.md
│   ├── 原理讲解.md
│   └── 实验报告.md
└── data/                    # 语料与模型（运行时生成，不入库）
```

## 📚 NLP 知识点对照

| 模块 | 文件 | NLP 知识点 |
|------|------|-----------|
| 中文分词 | `src/preprocess.py` | jieba 分词（DAG + HMM） |
| 词对齐 | `src/ibm_model.py` | IBM Model 1/2 + EM 算法 |
| 短语表 | `src/phrase_table.py` | 短语一致性抽取 + 双向概率 |
| 语言模型 | `src/language_model.py` | n-gram + Kneser-Ney 平滑 |
| 解码 | `src/decoder.py` | Beam Search + 对数线性模型 |
| 评测 | `src/evaluator.py` | BLEU（modified precision + BP） |

详细原理见 [`docs/原理讲解.md`](docs/原理讲解.md)，实验数据见 [`docs/实验报告.md`](docs/实验报告.md)。

## 🔧 技术细节

- **不依赖 GPU**：纯 CPU，3650 句训练约 2 秒。
- **不依赖外部 SMT 工具**：所有算法纯 Python 手写，代码透明可读。
- **数据**：内置约 3650 句中英句对（来自 Tatoeba，已过滤为纯简体）。
- **可复现**：IBM/EM 是确定性算法；语料切分用固定随机种子 42。

## ❓ 常见问题

**Q: 训练时提示"语料为空"？**
A: 先运行 `uv run python scripts/download_corpus.py` 或 `uv run python scripts/make_sample_corpus.py`。

**Q: 翻译结果有时是空？**
A: 这是 SMT 的正常现象——语料覆盖不到的短语组合会译空。约 3650 句的语料规模
下，日常短句多数能译出，但长句/冷门搭配可能无候选。要提升效果可扩大语料规模。
详见 `docs/实验报告.md` 的分析。
要提升效果，可接入完整 Tatoeba 语料（数十万句）。

**Q: Web 页面提示"模型未加载"？**
A: 先完成训练（第 4 步），生成 `data/models/zh-en` 和 `en-zh`。

**Q: 端口 8080 也被占用？**
A: 用环境变量改端口：`PORT=9000 uv run python app.py`。

**Q: 没有 uv 怎么办？**
A: 也可以用传统方式：
```bash
python -m venv .venv
source .venv/bin/activate
pip install jieba numpy flask tqdm pytest
```
然后所有 `uv run python X` 换成 `python X` 即可。

**Q: 安装 jieba 时出现 SyntaxWarning？**
A: 这是 jieba 库自身在 Python 3.12+ 上的已知警告（库内部未转义的正则字符串），
不影响功能，可忽略。

## 📖 参考文献

1. Koehn, P. (2010). *Statistical Machine Translation*. Cambridge University Press.
2. Brown et al. (1993). The Mathematics of Statistical Machine Translation. *Computational Linguistics*.
3. Kneser & Ney (1995). Improved backing-off for M-gram language modeling.
4. Papineni et al. (2002). BLEU: a Method for Automatic Evaluation of MT.
5. Tatoeba Project (https://tatoeba.org), CC-BY 2.0.
