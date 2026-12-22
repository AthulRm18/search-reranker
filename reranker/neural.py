"""Bi-encoder and cross-encoder inference on CPU with quantized ONNX models."""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = Path("models/onnx")
MAX_LENGTH = 64


class OnnxEncoder:
    def __init__(self, name, threads=None):
        path = MODEL_DIR / name
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or min(os.cpu_count() or 1, 8)
        self.session = ort.InferenceSession(str(path / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_LENGTH)
        self.tokenizer.enable_padding()

    def _batches(self, items, batch_size):
        """Yield (positions, outputs, mask), grouping similar lengths to avoid wasted padding."""
        lengths = [len(i) if isinstance(i, str) else sum(map(len, i)) for i in items]
        order = np.argsort(lengths, kind="stable")
        for start in range(0, len(items), batch_size):
            index = order[start : start + batch_size]
            encoded = self.tokenizer.encode_batch([items[i] for i in index])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], np.int64),
            }
            output = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})[0]
            yield index, output, feed["attention_mask"]


class BiEncoder(OnnxEncoder):
    def __init__(self, threads=None):
        super().__init__("bi_encoder", threads)

    def encode(self, texts, batch_size=64):
        """Mean-pooled, L2-normalised embeddings, one row per text."""
        out = np.zeros((len(texts), 384), np.float32)
        for index, hidden, mask in self._batches(texts, batch_size):
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out[index] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return out


class CrossEncoder(OnnxEncoder):
    def __init__(self, threads=None):
        super().__init__("cross_encoder", threads)

    def score(self, pairs, batch_size=64):
        """Relevance logit for each (query, product text) pair."""
        out = np.zeros(len(pairs), np.float32)
        for index, logits, _ in self._batches(pairs, batch_size):
            out[index] = logits[:, 0]
        return out
