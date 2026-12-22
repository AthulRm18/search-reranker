"""Download the pinned ONNX models used for semantic scoring (about 23 MB each).

python -m scripts.fetch_models
"""

import shutil

from huggingface_hub import hf_hub_download

from reranker.neural import MODEL_DIR

MODELS = {
    "bi_encoder": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "cross_encoder": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}
FILES = {"model.onnx": "onnx/model_quint8_avx2.onnx", "tokenizer.json": "tokenizer.json"}


def main():
    for name, (repo, revision) in MODELS.items():
        (MODEL_DIR / name).mkdir(parents=True, exist_ok=True)
        for target, source in FILES.items():
            shutil.copyfile(hf_hub_download(repo, source, revision=revision), MODEL_DIR / name / target)
        print(f"{name}: {repo}@{revision[:8]}")


if __name__ == "__main__":
    main()
