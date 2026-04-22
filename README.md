# 📘 SenseCheck: A Word-in-Context Ambiguity Explorer

> **ARI 525 — NLP | University of Michigan–Flint | Winter 2026**

> **Author:** Chaima Zaghouani

---

## 🔗 Live Demo

👉 **[Try SenseCheck on Hugging Face Spaces](https://huggingface.co/spaces/Chaimaza/SenseCheck-Ambiguity-Explorer)**

---

## 📌 What is SenseCheck?

Many words carry different meanings depending on context. The word **bank** can refer to a financial institution or the side of a river. **SenseCheck** is an NLP application that takes a target word and two sentences, and predicts whether the word is used with the **same meaning** or a **different meaning** across the two contexts.

It supports three models and explains each prediction:

| Model | Accuracy | F1 Score |
|---|---:|---:|
| **DistilBERT** | **0.6967** | **0.7113** |
| Naive Bayes | 0.6220 | 0.6253 |
| Logistic Regression | 0.5857 | 0.5880 |

---

## 🖼️ App Screenshot

![SenseCheck Gradio App](Figures/Screenshot.png)

---

## 📁 Repository Structure

```
SenseCheck-WiC-NLP/
│
├── Code/
│   ├── SenseCheck_notebook.ipynb    ← Full Google Colab notebook
│   └── README.md                    ← How to run the code + results
│
├── Dataset/
│   ├── README.md                    ← Dataset description and how to load it
│   └── splits_info.txt              ← Train / validation / test split details
│
├── Demo/
│   ├── README.md                    ← Demo instructions and video link
│   └── SenseCheck_NLP_APP_Chaima_Zaghouani.mp4  ← Demo video
│
├── Report/
│   ├── User_Guide.md                ← Full user guide (GitHub version)
│   └── User_Guide.pdf               ← Final formatted report (for submission)
│
├── Figures/
│   └── Screenshot.png               ← Screenshot of the Gradio app
│
├── saved_models/
│   ├── nb_wic_tuned.joblib          ← Trained Naive Bayes pipeline
│   ├── lr_wic_tuned.joblib          ← Trained Logistic Regression pipeline
│   ├── model_comparison_results.csv ← Final evaluation results
│   ├── distilbert_wic_tuned/        ← Fine-tuned DistilBERT (model.safetensors missing — see README)
│   └── README.md                    ← Instructions to download missing model file
│
├── README.md                        ← Main project overview 
└── .gitignore
```

---

## 🚀 Quick Start

**Option 1 — Live demo (no setup needed):**
👉 https://huggingface.co/spaces/Chaimaza/SenseCheck-Ambiguity-Explorer

**Option 2 — Run the notebook in Google Colab:**
See [`Code/README.md`](Code/README.md) for step-by-step instructions.

---

## 📖 Documentation

- ⚙️ How to run the code → [`Code/README.md`](Code/README.md)
- 📊 Dataset details → [`Dataset/README.md`](Dataset/README.md)
- 🎥 Demo video → [Watch the demo](Demo/SenseCheck_NLP_APP_Chaima_Zaghouani.mp4)
- 📘 Full user guide → [`Report/User_Guide.md`](Report/User_Guide.md)
- 📄 PDF version → [`Report/User_Guide.pdf`](Report/User_Guide.pdf)
- 🤖 Model files → [`saved_models/README.md`](saved_models/README.md)

