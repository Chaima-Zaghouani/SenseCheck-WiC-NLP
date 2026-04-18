# 📂 Dataset — Word-in-Context (WiC)

This folder contains information about the dataset used in SenseCheck, along with the custom splits created for this project.

---

## 📖 Dataset Overview

**Name:** Word-in-Context (WiC)  
**Source:** SuperGLUE Benchmark  
**Task:** Binary classification — given a target word and two sentences, predict whether the word has the **same meaning** (1) or a **different meaning** (0) across the two contexts.  
**Language:** English  
**Domain:** General (sourced from WordNet and VerbNet lexicographic resources)

---

## 📥 How to Download

The dataset is publicly available via Hugging Face Datasets. No manual download needed:

```python
from datasets import load_dataset

dataset = load_dataset("super_glue", "wic")
print(dataset)
```

This will automatically download and cache the dataset locally.

---

## 📊 Dataset Size

### Official SuperGLUE Splits

| Split | Size | Labels Available |
|---|---:|---|
| Train | 5,428 | ✅ Yes |
| Validation | 638 | ✅ Yes |
| Test | 1,400 | ❌ No (benchmark practice) |

**Total labeled examples available:** 6,066

---

## 🔀 Custom Splits (Used in This Project)

Since the official test split does not expose labels, the labeled train and validation sets were combined and re-split using **stratified sampling** to ensure balanced class distribution across all splits.

| Split | Size | Percentage |
|---|---:|---:|
| Train | 4,246 | 70% |
| Validation | 910 | 15% |
| Test | 910 | 15% |

See `splits_info.txt` for the exact label distribution in each split.

---

## 🗂️ Each Example Contains

| Field | Type | Description |
|---|---|---|
| `word` | string | The target word (lemma) |
| `sentence1` | string | First sentence containing the word |
| `sentence2` | string | Second sentence containing the word |
| `start1` / `end1` | int | Character span of the word in sentence 1 |
| `start2` / `end2` | int | Character span of the word in sentence 2 |
| `label` | int | 0 = Different Meaning, 1 = Same Meaning |

---

## 🧪 Example

```
Word:       play
Sentence 1: The children play outside.
Sentence 2: We watched a Shakespeare play.
Label:      0 (Different Meaning)
```

```
Word:       run
Sentence 1: I run every morning before class.
Sentence 2: They run every morning before work.
Label:      1 (Same Meaning)
```

---

## ⚖️ Class Distribution

The dataset is approximately **balanced**:

| Label | Class | Count (full labeled set) |
|---|---|---:|
| 0 | Different Meaning | ~3,033 |
| 1 | Same Meaning | ~3,033 |

---

## 📜 Citation

```
@inproceedings{pilehvar-camacho-collados-2019-wic,
  title     = {WiC: the Word-in-Context Dataset for Evaluating Context-Sensitive Meaning Representations},
  author    = {Pilehvar, Mohammad Taher and Camacho-Collados, Jose},
  booktitle = {Proceedings of NAACL-HLT 2019},
  year      = {2019}
}
```

---

## 🔗 Links

- SuperGLUE Benchmark: https://super.gluebenchmark.com/
- Hugging Face Dataset Card: https://huggingface.co/datasets/super_glue
- Original WiC paper: https://arxiv.org/abs/1808.09121
