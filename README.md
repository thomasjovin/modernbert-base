# ModernBERT-base

Offline mirror of [Answer.AI / LightOn's ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), for use on machines that can access GitHub but cannot access Hugging Face.

This is the original pretrained English checkpoint: approximately 149 million parameters, 22 layers, and support for up to 8,192 tokens. The weights and tokenizer are unmodified.

**This checkpoint needs fine-tuning on your labeled examples before it can classify customer chatbot intents.** It is pretrained for masked language modeling; loading a classification head creates new, untrained classifier weights. Predictions from that head are not meaningful until it has been trained.

## Contents and source

| Path | Contents |
| --- | --- |
| `model/` | Original configuration, tokenizer, special-token metadata, and upstream model card |
| `model/model.safetensors` | Original weights, downloaded separately from the GitHub release (598,635,032 bytes) |
| `SHA256SUMS` | Checksums for the model files and license |
| `LICENSE` | Apache License 2.0 |

Source: `answerdotai/ModernBERT-base`, pinned to revision [`8949b909ec900327062f0ebf497f51aef5e6f0c8`](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8).

The original model card is preserved as `model/MODEL_CARD.md`. The Safetensors weights are sufficient for PyTorch/Transformers; duplicate PyTorch pickle weights and alternative ONNX exports are omitted. As in [laya-english](https://github.com/thomasjovin/laya-english), the weights are a release asset because they exceed GitHub's 100 MB Git file limit. Cloning or downloading the repository ZIP alone does not include the weights.

## Download using GitHub only

```bash
git clone https://github.com/thomasjovin/modernbert-base.git
cd modernbert-base

curl --fail --location --retry 3 \
  --output model/model.safetensors \
  https://github.com/thomasjovin/modernbert-base/releases/download/v1.0/model.safetensors

# Linux:
sha256sum --check SHA256SUMS
# macOS alternative:
# shasum -a 256 --check SHA256SUMS
```

Alternatively, download the repository ZIP and the weights from the [v1.0 release](https://github.com/thomasjovin/modernbert-base/releases/tag/v1.0), then place the weights inside `model/`.

## Load locally

Use Python 3.10+ and a compatible PyTorch installation. ModernBERT support starts in Transformers 4.48. These dependencies come from PyPI or your internal package mirror; they are not bundled here.

```bash
python -m pip install "torch>=2.2" "transformers>=4.48,<5" safetensors
export HF_HUB_OFFLINE=1
```

If the destination machine also cannot access PyPI, obtain dependency wheels separately for its operating system, Python version, and CPU/GPU.

Run from this repository's root:

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("model", local_files_only=True)
model = AutoModelForMaskedLM.from_pretrained(
    "model",
    local_files_only=True,
    attn_implementation="eager",
    reference_compile=False,
)
model.eval()
```

The explicit local path and `local_files_only=True` prevent model downloads. Eager attention and disabled compilation provide a simple starting point without requiring Flash Attention.

## Starting point for intent fine-tuning

For a single intent per message, replace these example labels with your actual intent names:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

labels = ["reset_password", "track_order", "cancel_order", "other"]
id2label = dict(enumerate(labels))
label2id = {label: index for index, label in id2label.items()}

tokenizer = AutoTokenizer.from_pretrained("model", local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(
    "model",
    local_files_only=True,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id,
    problem_type="single_label_classification",
    attn_implementation="eager",
    reference_compile=False,
)
```

A warning about newly initialized classifier weights is expected. Fine-tune this model on `(message, intent)` examples and evaluate on held-out examples before using its predictions. For short chatbot messages, a tokenization limit of 256 or 512 tokens is a reasonable starting point. An `other` intent also needs representative training examples.

After training, use `model.save_pretrained("intent-model")` and `tokenizer.save_pretrained("intent-model")` to save a local checkpoint. Load that directory with `local_files_only=True` for offline inference.

## License

The upstream model is published under Apache-2.0. See `LICENSE` and `model/MODEL_CARD.md` for attribution, usage information, limitations, and the authors' citation.
