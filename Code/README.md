# 💻 Code — How to Run SenseCheck

This folder contains the full Google Colab notebook used to build, train, evaluate, and deploy SenseCheck.

---

## 📓 File

| File | Description |
|---|---|
| `SenseCheck_notebook.ipynb` | Complete notebook: data loading, model training, evaluation, error analysis, and Gradio app |

---

## ▶️ Running the Notebook in Google Colab

### Step 1 — Open in Colab

1. Go to [Google Colab](https://colab.research.google.com/)
2. Click **File → Upload notebook**
3. Upload `SenseCheck_notebook.ipynb`

Or, if this repository is public, you can open it directly:  
`File → Open notebook → GitHub → paste the repo URL`

### Step 2 — Enable GPU (important for DistilBERT)

1. In Colab, go to **Runtime → Change runtime type**
2. Set **Hardware accelerator** to **T4 GPU**
3. Click **Save**

> ⚠️ Without a GPU, the DistilBERT fine-tuning step (Cell 12–13) will be very slow (several hours vs. ~40 minutes on GPU).

### Step 3 — Run all cells in order

Click **Runtime → Run all**, or run each cell with `Shift + Enter`.

The notebook is organized into 20 numbered sections. You can run them from top to bottom without any changes.

---

## 📋 Notebook Structure

| Section | Description |
|---|---|
| 1–2 | Install and import dependencies |
| 3 | Set random seed for reproducibility |
| 4 | Load the WiC dataset from SuperGLUE |
| 5 | Create custom stratified train / val / test splits |
| 6–7 | Build input text and verify label distribution |
| 8 | Train and tune Naive Bayes and Logistic Regression |
| 9 | Save classical models to disk |
| 10–11 | Prepare DistilBERT inputs with target-word markers |
| 12 | Hyperparameter search for DistilBERT |
| 13 | Final DistilBERT training on train + validation |
| 14 | Evaluate all models on held-out test set |
| 15 | Confusion matrix and classification reports |
| 16 | F1 bar chart comparing all models |
| 17 | Error analysis on best model |
| 18 | Save all models to `saved_models/` |
| 19 | Load saved models and define prediction functions |
| 20 | Launch the Gradio app |

---

## ⏱️ Expected Runtimes

| Step | Runtime (GPU T4) | Runtime (CPU only) |
|---|---|---|
| Environment setup (Cells 1–2) | ~3 min | ~5 min |
| Data loading and splitting (Cells 3–7) | ~1 min | ~2 min |
| Classical model training (Cell 8) | < 10 sec | < 10 sec |
| DistilBERT hyperparameter search (Cell 12) | ~40 min | Several hours |
| Final DistilBERT training (Cell 13) | ~20 min | Several hours |
| Evaluation and plots (Cells 14–17) | ~5 min | ~10 min |
| Gradio app launch (Cell 20) | Instant | Instant |

---

## 📦 Dependencies

All dependencies are installed automatically in Cell 1 of the notebook. The pinned versions used are:

```
numpy==1.26.4
pandas==2.2.2
scipy==1.13.1
scikit-learn==1.5.2
joblib==1.4.2
datasets>=2.18,<4.0
transformers>=4.45,<4.58
evaluate>=0.4,<0.5
gradio==5.49.1
torch (installed by Colab)
```

---

## 📊 Results Produced by the Notebook

After running all cells, the notebook produces:

### Model Comparison Table (Cell 14)

| Model | Accuracy | F1 Score | Train Time (s) | Inference (s/sample) |
|---|---:|---:|---:|---:|
| **DistilBERT** | **0.7000** | **0.7256** | ~2400 | ~1.2 |
| Naive Bayes | 0.6220 | 0.6253 | < 1 | < 0.001 |
| Logistic Regression | 0.5857 | 0.5880 | ~3 | < 0.001 |

### DistilBERT Classification Report (Cell 15)

```
                   precision  recall  f1-score  support

Different Meaning     0.7044  0.6726    0.6881      ...
    Same Meaning      0.6966  0.7276    0.7118      ...

         accuracy                       0.7000      ...
        macro avg     0.7005  0.7001    0.6999      ...
```

### Confusion Matrix

The DistilBERT confusion matrix (Cell 15) shows a roughly balanced performance across both classes, with slightly higher recall for "Same Meaning."

### Error Analysis (Cell 17)

The most difficult target words for the best model were highly polysemous words such as `light`, `run`, `bank`, and `play` — words with many closely related senses that are genuinely hard to distinguish from context alone.

---

## 💾 Saved Outputs

After running the full notebook, the following files are saved to `saved_models/`:

```
saved_models/
├── nb_wic_tuned.joblib              ← Naive Bayes pipeline
├── lr_wic_tuned.joblib              ← Logistic Regression pipeline
├── model_comparison_results.csv     ← Results table
└── distilbert_wic_tuned/            ← Fine-tuned DistilBERT
    ├── config.json
    ├── model.safetensors
    ├── tokenizer_config.json
    ├── vocab.txt
    └── ...
```

> To avoid rerunning training every time you use the app, these saved files are loaded in Cell 19 and used by the Gradio app in Cell 20.

---

## 🛠️ Troubleshooting

**ImportError / version conflicts on numpy or scipy:**  
Run Cell 1 first (the environment repair cell), then restart the runtime: **Runtime → Restart runtime**, and run all cells again.

**DistilBERT training is extremely slow:**  
Make sure GPU is enabled: **Runtime → Change runtime type → T4 GPU**.

**Gradio app doesn't launch:**  
Make sure you ran Cells 19 (load models) before Cell 20. If models are not found, re-run from Cell 8.

**`KeyError: 'label'` when loading the WiC test split:**  
This is expected — the official WiC test split does not expose labels. The notebook handles this by building a custom split from the official train + validation data (Cell 5).
