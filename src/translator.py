"""高层翻译 API：整合 IBM 模型、短语表、语言模型、解码器。

提供简洁的 train / save / load / translate 接口，对用户隐藏内部细节。
中英互译通过训练两个方向的 Translator 实例实现。
"""
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

from src.decoder import BeamSearchDecoder
from src.ibm_model import IBMModel1
from src.language_model import NGramLM
from src.phrase_table import PhraseTable
from src.preprocess import tokenize_en, tokenize_zh


class Translator:
    """单方向翻译器（如 zh→en 或 en→zh）。"""

    def __init__(self, src_lang: str = "zh", tgt_lang: str = "en"):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.ibm: Optional[IBMModel1] = None
        self.phrase_table: Optional[PhraseTable] = None
        self.lm: Optional[NGramLM] = None
        self.decoder: Optional[BeamSearchDecoder] = None
        self._tokenizer = {"zh": tokenize_zh, "en": tokenize_en}[src_lang]
        self._detokenizer_lang = tgt_lang
        self._lm_n = 3  # 语言模型阶数（save 时记录）

    def train_from_pairs(
        self,
        pairs: List[Tuple[List[str], List[str]]],
        ibm_iters: int = 10,
        lm_n: int = 3,
    ) -> None:
        """从已分词的句对列表训练。"""
        self._lm_n = lm_n
        # 1. IBM Model 1 词对齐
        self.ibm = IBMModel1()
        self.ibm.train(pairs, iters=ibm_iters)
        # 2. 短语表
        aligned = [(s, t, self.ibm.align(s, t)) for s, t in pairs]
        self.phrase_table = PhraseTable()
        self.phrase_table.build(aligned)
        # 3. 目标语言模型
        self.lm = NGramLM(n=lm_n)
        tgt_sents = [t for _, t in pairs]
        self.lm.train(tgt_sents)
        # 4. 解码器
        self.decoder = BeamSearchDecoder(self.phrase_table, self.lm, beam=20)

    def translate(self, text: str) -> str:
        """翻译单个句子。"""
        if not self.decoder:
            raise RuntimeError("模型未训练或加载")
        src_tokens = self._tokenizer(text)
        if not src_tokens:
            return ""
        tgt_tokens = self.decoder.decode(src_tokens)
        return self._detokenize(tgt_tokens)

    def _detokenize(self, tokens: List[str]) -> str:
        """把 token 列表还原为字符串。"""
        if self._detokenizer_lang == "zh":
            return "".join(tokens)
        else:
            # 英文：简单空格连接，标点贴附到前一个 token
            out = []
            for t in tokens:
                if t in ".,!?;:。，！？；：" and out:
                    out[-1] += t
                else:
                    out.append(t)
            return " ".join(out)

    def save(self, model_dir: str) -> None:
        """保存模型到目录。"""
        d = Path(model_dir)
        d.mkdir(parents=True, exist_ok=True)
        meta = {
            "src_lang": self.src_lang,
            "tgt_lang": self.tgt_lang,
            "lm_n": self._lm_n,
        }
        (d / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # IBM + 短语表用 pickle
        with open(d / "ibm.pkl", "wb") as f:
            pickle.dump(dict(self.ibm.translation_table), f)
        with open(d / "phrase_table.pkl", "wb") as f:
            pickle.dump({
                "pair_count": dict(self.phrase_table.pair_count),
                "e_total": dict(self.phrase_table.e_total),
                "f_total": dict(self.phrase_table.f_total),
            }, f)
        # 语言模型用其自己的 save
        self.lm.save(str(d / "lm.json"))

    def load(self, model_dir: str) -> None:
        """从目录加载模型。"""
        d = Path(model_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.src_lang = meta["src_lang"]
        self.tgt_lang = meta["tgt_lang"]
        self._lm_n = meta.get("lm_n", 3)
        self._tokenizer = {"zh": tokenize_zh, "en": tokenize_en}[self.src_lang]
        self._detokenizer_lang = self.tgt_lang

        self.ibm = IBMModel1()
        with open(d / "ibm.pkl", "rb") as f:
            self.ibm.translation_table = pickle.load(f)
        self.phrase_table = PhraseTable()
        with open(d / "phrase_table.pkl", "rb") as f:
            data = pickle.load(f)
            self.phrase_table.pair_count = defaultdict(int, data["pair_count"])
            self.phrase_table.e_total = defaultdict(int, data["e_total"])
            self.phrase_table.f_total = defaultdict(int, data["f_total"])
        # LM 阶数从 meta 读
        self.lm = NGramLM(n=self._lm_n)
        self.lm.load(str(d / "lm.json"))
        self.decoder = BeamSearchDecoder(self.phrase_table, self.lm, beam=20)
