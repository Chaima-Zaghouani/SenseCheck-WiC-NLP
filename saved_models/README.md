# 🗂️ Saved Models

This folder contains the trained model files for SenseCheck.

> ⚠️ **Note:** One file is missing from this repository due to GitHub's 100 MB file size limit — see the section below.

---

## ⚠️ Missing File: `model.safetensors`

All files for the fine-tuned DistilBERT model are included in this repository **except** `model.safetensors` (255 MB), which exceeds GitHub's file size limit.

To use the DistilBERT model, download `model.safetensors` and place it inside `saved_models/distilbert_wic_tuned/`:

**Option A — Regenerate by running the notebook (recommended):**
Run the full notebook in `Code/` (Cells 1–18) and it will automatically save `model.safetensors` to the correct location. See [`Code/README.md`](../Code/README.md) for step-by-step instructions.

**Option B — Download from Hugging Face:**
```python
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="distilbert-base-uncased",
    filename="model.safetensors",
    local_dir="saved_models/distilbert_wic_tuned"
)
```

---

## 📁 Folder Structure

```
saved_models/
├── nb_wic_tuned.joblib              ✅ included — Naive Bayes pipeline (~1 MB)
├── lr_wic_tuned.joblib              ✅ included — Logistic Regression pipeline (~5 MB)
├── model_comparison_results.csv     ✅ included — Final test results table
└── distilbert_wic_tuned/
    ├── config.json                  ✅ included
    ├── tokenizer_config.json        ✅ included
    ├── tokenizer.json               ✅ included
    ├── special_tokens_map.json      ✅ included
    ├── vocab.txt                    ✅ included
    └── model.safetensors            ❌ download manually (255 MB — too large for GitHub)
```

---

## 🔄 Loading the Models in Python

Once `model.safetensors` is in place, load all models as follows:

```python
import joblib
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Classical models
nb_pipeline = joblib.load("saved_models/nb_wic_tuned.joblib")
lr_pipeline = joblib.load("saved_models/lr_wic_tuned.joblib")

# DistilBERT
bert_tokenizer = AutoTokenizer.from_pretrained("saved_models/distilbert_wic_tuned")
bert_model = AutoModelForSequenceClassification.from_pretrained("saved_models/distilbert_wic_tuned")
bert_model.eval()

print("All models loaded successfully.")
```

---

## 📊 Model Comparison Results

The file `model_comparison_results.csv` contains the final evaluation results on the held-out test set:

| Model | Accuracy | F1 Score | Train Time (s) | Inference (s/sample) |
|---|---:|---:|---:|---:|
| **DistilBERT** | **0.6967** | **0.7113** | ~215 | ~0.002 |
| Naive Bayes | 0.6220 | 0.6253 | < 1 | < 0.001 |
| Logistic Regression | 0.5857 | 0.5880 | ~3 | < 0.001 |

---

## ℹ️ Model Details

### `nb_wic_tuned.joblib`

A scikit-learn `Pipeline` containing:
- `CountVectorizer(ngram_range=(1,1), min_df=2, max_df=0.98)`
- `MultinomialNB(alpha=0.1)`

### `lr_wic_tuned.joblib`

A scikit-learn `Pipeline` containing:
- `TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, norm='l2')`
- `LogisticRegression(C=8.0, class_weight='balanced', solver='liblinear')`

### `distilbert_wic_tuned/`

A fine-tuned `distilbert-base-uncased` model for binary sequence classification:
- Label 0 → `Different Meaning`
- Label 1 → `Same Meaning`
- Fine-tuned for 5 epochs with `lr=3e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`
- Trained on WiC (train + validation splits combined, ~5,156 examples)
