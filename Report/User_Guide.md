# 📘 SenseCheck: A Word-in-Context Ambiguity Explorer

> **ARI 525 — NLP | University of Michigan–Flint | Winter 2026**
> **Author:** Chaima Zaghouani
> **Live Demo:** 👉 https://huggingface.co/spaces/Chaimaza/SenseCheck-Ambiguity-Explorer

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Usage](#2-usage)
3. [Documentation](#3-documentation)
   - 3.1 [Task Definition](#31-task-definition)
   - 3.2 [Dataset](#32-dataset)
   - 3.3 [System Pipeline](#33-system-pipeline)
   - 3.4 [Frameworks Used](#34-frameworks-used)
   - 3.5 [Models](#35-models)
   - 3.6 [Experiments](#36-experiments)
   - 3.7 [Explanation Design](#37-explanation-design)
4. [Contributions](#4-contributions)
5. [Limitations](#5-limitations)
6. [AI Tool Usage](#6-ai-tool-usage)
7. [Project Structure](#7-project-structure)
8. [References](#8-references)


---

## 1. Introduction

Understanding what a word *means* in a given sentence is one of the oldest and hardest problems in natural language processing. Many words are **polysemous**, meaning they carry different senses depending on context. The word *bank*, for example, can refer to a financial institution or the side of a river. Automatically detecting which sense a speaker intends — and whether two uses of the same word share that sense — is known as **Word Sense Disambiguation (WSD)**.

**SenseCheck** is an interactive NLP application that tackles a specific formulation of this problem called **Word-in-Context (WiC)**: given a target word and two sentences that each contain it, predict whether the word is used with the **same meaning** or a **different meaning** across the two contexts.

The application is designed to be approachable for non-technical audiences while remaining technically grounded. Anyone can visit the live demo, type in a word and two sentences, and immediately see a prediction alongside an explanation of how the model reached its decision. Under the hood, three different NLP models are available — ranging from a simple count-based Naive Bayes classifier to a fine-tuned transformer — letting users (and researchers) directly compare how classical and modern approaches handle the same ambiguity problem.

---

## 2. Usage

### 🔗 Live Demo

👉 **https://huggingface.co/spaces/Chaimaza/SenseCheck-Ambiguity-Explorer**

No installation required. The app runs entirely in your browser via Hugging Face Spaces.

### ▶️ How to Use

1. Open the demo link above
2. Enter a **Target Word** (e.g., `light`)
3. Enter **Sentence 1** (a sentence containing that word)
4. Enter **Sentence 2** (a second sentence containing the same word)
5. Choose a **model** from the dropdown:
   - `Naive Bayes`
   - `Logistic Regression`
   - `DistilBERT`
6. Click **Submit**

### 📊 Output

The system returns three pieces of information:

- **Prediction** — `Same Meaning` or `Different Meaning`
- **Confidence score** — a probability value between 0 and 1
- **Explanation** — a model-specific description of the reasoning behind the prediction

### 🧪 Example Inputs and Outputs

**Example 1 — Different Meaning (polysemy)**

| Field | Value |
|---|---|
| Word | `play` |
| Sentence 1 | *The children play outside.* |
| Sentence 2 | *We watched a Shakespeare play.* |
| Model | Logistic Regression |
| **Prediction** | **Different Meaning** |
| Explanation | Top TF-IDF signals push toward Different Meaning; "children" and "watched" carry opposite contextual weight |

*Why this is interesting:* "play" is a verb in sentence 1 and a noun in sentence 2. The model correctly identifies the shift in part of speech as a cue for sense difference.

---

**Example 2 — Same Meaning**

| Field | Value |
|---|---|
| Word | `run` |
| Sentence 1 | *I run every morning before class.* |
| Sentence 2 | *They run every morning before work.* |
| Model | DistilBERT |
| **Prediction** | **Same Meaning** |
| Explanation | DistilBERT predicts Same Meaning with high confidence based on the contextual usage of "run" across both sentences |

*Why this is interesting:* Both sentences use "run" as a physical activity. DistilBERT picks up on the shared context even though the subjects and surrounding words differ.

---

**Example 3 — Different Meaning (classic ambiguity)**

| Field | Value |
|---|---|
| Word | `bank` |
| Sentence 1 | *She went to the bank to withdraw money.* |
| Sentence 2 | *They sat on the bank of the river.* |
| Model | Naive Bayes |
| **Prediction** | **Different Meaning** |
| Explanation | Naive Bayes token signals: "money" → Different Meaning; "river" → Different Meaning |

---

### ▶️ Run Locally (Optional)

```bash
git clone https://huggingface.co/spaces/Chaimaza/SenseCheck-Ambiguity-Explorer
cd SenseCheck-Ambiguity-Explorer
pip install -r requirements.txt
python app.py
```

The app will launch at `http://localhost:7860`.

---

## 3. Documentation

### 3.1 Task Definition

SenseCheck addresses the **Word-in-Context (WiC)** task, a binary classification problem defined as follows:

- **Input:** a target word *w*, sentence *S₁* containing *w*, and sentence *S₂* containing *w*
- **Output:** a binary label
  - `1` → Same Meaning
  - `0` → Different Meaning

This task is harder than it appears: the model cannot simply look up a word in a dictionary. It must reason about how the surrounding words, syntax, and semantics constrain which sense of *w* is active in each sentence.

---

### 3.2 Dataset

The project uses the **Word-in-Context (WiC)** dataset from the **SuperGLUE** benchmark ([Wang et al., 2019](https://super.gluebenchmark.com/)).

**Collection:** The WiC dataset was constructed from lexicographic resources, primarily WordNet and VerbNet. Each example was created by identifying two sentences that use the same word lemma, then annotating by human experts whether the sense is shared. The annotation process relied on dictionary-grade sense distinctions.

**Format:** Each example contains:
- `word` — the target word (lemma)
- `sentence1`, `sentence2` — the two context sentences
- `start1`, `end1`, `start2`, `end2` — character-level spans marking the exact position of the target word in each sentence
- `label` — 0 (Different Meaning) or 1 (Same Meaning)

**Size and splits:** The official SuperGLUE release provides a labeled training set and a labeled validation set. The official test labels are not publicly released (a common benchmark practice). For this project, the labeled train and validation sets were combined (~6,000 examples) and re-split as follows:

| Split | Size | Purpose |
|---|---|---|
| Train | 70% | Model training |
| Validation | 15% | Hyperparameter tuning |
| Test | 15% | Final held-out evaluation |

All splits were created using **stratified sampling** to preserve the label distribution (approximately 50/50 Same vs. Different Meaning).

> **Note on data split:** The official WiC test split did not expose labels in the Colab notebook environment, so the labeled official train and validation data were combined and re-split. Final model comparisons are reported on this held-out test set, which was never seen during training or tuning.

**Class distribution:** The dataset is approximately balanced, with roughly equal numbers of Same Meaning and Different Meaning examples.

---

### 3.3 System Pipeline

The following steps describe how a user's input is transformed into an output:

```
User Input
  │  (word + sentence1 + sentence2 + model choice)
  ▼
Input Formatting
  │  Classical: concatenate into structured pair_text string
  │  DistilBERT: insert [TGT]...[/TGT] markers around target word spans
  ▼
Model Prediction
  │  Naive Bayes:         CountVectorizer → MultinomialNB
  │  Logistic Regression: TfidfVectorizer → LogisticRegression
  │  DistilBERT:          Tokenizer → Fine-tuned DistilBERT → Softmax
  ▼
Confidence Score
  │  Classical: predict_proba (sklearn)
  │  DistilBERT: softmax over logits (PyTorch)
  ▼
Explanation Generation
  │  NB: top 3 token signals by log-probability difference
  │  LR: top 3 TF-IDF feature contributions (coef × value)
  │  DistilBERT: template sentence with label + confidence
  ▼
Display Output
     (Prediction | Confidence | Explanation)
```

---

### 3.4 Frameworks Used

| Framework | Version | Purpose |
|---|---|---|
| **scikit-learn** | 1.5.2 | Classical model pipelines, vectorizers, metrics |
| **Hugging Face Transformers** | ≥4.45 | DistilBERT tokenizer, model, Trainer API |
| **Hugging Face Datasets** | ≥2.18 | Loading the WiC / SuperGLUE dataset |
| **PyTorch** | (latest) | Tensor operations and model inference backend |
| **Gradio** | 5.49.1 | Web-based interactive UI |
| **Hugging Face Spaces** | — | Cloud deployment and hosting |
| **NumPy / pandas** | 1.26.4 / 2.2.2 | Data manipulation and experiment tracking |
| **joblib** | ≥1.3 | Saving and loading classical model pipelines |
| **evaluate** | ≥0.4 | Metric computation during transformer training |

---

### 3.5 Models

#### Naive Bayes

**Architecture:** A `MultinomialNB` classifier (scikit-learn) paired with a `CountVectorizer`.

**Input representation:** The word and both sentences are concatenated into a single string of the form: `"Target word: {w} [SEP] Context 1: {s1} [SEP] Context 2: {s2}"`. The CountVectorizer converts this into a bag-of-words count vector (unigrams only, `min_df=2`, `max_df=0.98`).

**Training:** The model learns the log-probability of each token given each class (Same / Different Meaning). Laplace smoothing with `alpha=0.1` was selected through tuning.

**Compute requirements:** Extremely lightweight. Training takes under 1 second on CPU. Inference is nearly instantaneous.

**Limitations:** No notion of word order or context window. Treats the two sentences as one long document, so it cannot distinguish *how* the word is used differently in each.

---

#### Logistic Regression

**Architecture:** A `LogisticRegression` classifier (scikit-learn) paired with a `TfidfVectorizer`.

**Input representation:** Same concatenated format as Naive Bayes. The TF-IDF vectorizer uses bigrams (`ngram_range=(1, 2)`), sublinear TF scaling, and L2 normalization. This gives the model slightly richer lexical representations than raw counts.

**Training:** Regularization strength `C=8.0` and balanced class weights were selected through tuning. The `liblinear` solver was used with `max_iter=4000`.

**Compute requirements:** Lightweight. Training takes a few seconds on CPU.

**Limitations:** Still bag-of-words at heart. Bigrams provide some local context, but the model cannot represent long-range dependencies or the actual position of the target word within each sentence.

---

#### DistilBERT

**Architecture:** `distilbert-base-uncased` fine-tuned for sequence pair classification, using the Hugging Face `AutoModelForSequenceClassification` wrapper with 2 output labels.

**Pre-training:** DistilBERT is a distilled version of BERT (Sanh et al., 2019). It retains ~97% of BERT's performance while being 40% smaller and 60% faster. It was pre-trained on English Wikipedia and BooksCorpus using masked language modeling and a distillation objective. The model has ~66M parameters.

**Fine-tuning procedure:**
- Target word spans were marked with `[TGT]...[/TGT]` tokens to explicitly draw the model's attention to the relevant word
- Input was formatted as a sentence pair: `"Target word: {w}. Context 1: {marked_s1}"` paired with `"Context 2: {marked_s2}"`
- The model was trained using the Hugging Face `Trainer` API
- Best hyperparameters selected via a small search: learning rate = `3e-5`, 5 epochs, batch size = 8, weight decay = 0.01, warmup ratio = 0.1
- Model selection was based on best validation F1 score
- Final model was retrained on the combined train + validation set before test evaluation

**Compute requirements:** Requires a GPU for reasonable training time (5 epochs took approximately 3–4 minutes per run on a Colab T4 GPU). CPU inference is functional but slow (~1–2 seconds per example).

**Known biases and limitations:** DistilBERT inherits the biases of its pre-training corpus (Wikipedia and BooksCorpus), which overrepresents formal English and may underperform on informal or domain-specific language. The model was fine-tuned on a relatively small dataset (~5,000 training examples, train + validation combined), which limits generalization to rare or highly technical words.

---

### 3.6 Experiments

All three models were evaluated on the same held-out test set created from the stratified re-split described in Section 3.2. In addition to accuracy and F1 score, training time and per-sample inference time were measured, since real-world deployment requires considering the speed-accuracy trade-off.

#### Hyperparameter Tuning — Classical Models

A small grid search was conducted for each classical model on the validation set:

**Naive Bayes** — searched over `alpha` ∈ {0.01, 0.1, 0.5, 1.0} and `ngram_range` ∈ {(1,1), (1,2)}. Best: `alpha=0.1`, `ngram_range=(1,1)`.

**Logistic Regression** — searched over `C` ∈ {1.0, 4.0, 8.0, 12.0} and `ngram_range` ∈ {(1,1), (1,2)}. Best: `C=8.0`, `ngram_range=(1,2)`.

#### Hyperparameter Tuning — DistilBERT

A small search over learning rate ∈ {2e-5, 3e-5} (both run for 5 epochs) was conducted, with model selection based on validation F1. Best configuration: `lr=3e-5`, `num_train_epochs=5`.

#### Final Test Results

| Model | Accuracy | F1 Score | Train Time | Inference (s/sample) |
|---|---:|---:|---:|---:|
| **DistilBERT** | **0.6967** | **0.7113** | ~215 | ~0.002 |
| Naive Bayes | 0.6220 | 0.6253 | <1s | <0.001s |
| Logistic Regression | 0.5857 | 0.5880 | ~3s | <0.001s |

**Conclusion:** DistilBERT achieves the highest accuracy and F1 score, which is expected given its contextual representations and access to rich pre-trained language knowledge. The 7–14 point gap in F1 over classical models reflects the fundamental limitation of bag-of-words approaches for a task that requires understanding *how* a word is used, not just *which* words appear nearby.

Notably, Logistic Regression underperforms Naive Bayes on this task despite being a more powerful model in general. This is likely because the WiC feature space is very sparse and the TF-IDF representation does not provide enough discriminative signal when the two sentences share many surface-level words.

For a production system prioritizing speed, Naive Bayes is a reasonable baseline. For best accuracy, DistilBERT is the clear choice.

#### Error Analysis

The DistilBERT model was most likely to fail on:
- **Highly polysemous words** with many closely related senses (e.g., *light*, *run*, *bank*) — the boundaries between senses are genuinely ambiguous
- **Short or minimal context sentences** — where even a human would find it hard to determine sense
- **Same-form different-sense pairs** where both sentences look syntactically similar but carry different meanings

---

### 3.7 Explanation Design

Each model provides a tailored explanation to help users understand the prediction:

**Naive Bayes explanations** identify the top 3 tokens with the highest log-probability difference between Same Meaning and Different Meaning classes. Stopwords and boilerplate tokens (like "the", "a", "word") are filtered out, so only semantically meaningful tokens are shown.

**Logistic Regression explanations** identify the top 3 active features (TF-IDF weight × classifier coefficient) that most strongly pushed the prediction in the predicted direction.

**DistilBERT explanations** are template-based: the model reports its label and confidence score alongside a statement about contextual usage. Because transformer internals are harder to interpret, the explanation is designed to be transparent about this limitation rather than fabricating a false sense of interpretability.

---

## 4. Contributions

The following describes what was built and why it goes beyond simply importing an existing tool:

**Custom data pipeline:** Rather than using a pre-split benchmark blindly, a new stratified train/validation/test split was constructed from the available labeled data. This enabled proper held-out evaluation and apples-to-apples comparison across models.

**Target-word marking for DistilBERT:** Standard WiC approaches simply concatenate sentences. This system inserts `[TGT]...[/TGT]` markers around the character-level span of the target word in each sentence before tokenization. This gives the transformer an explicit signal about *which* word to focus on, improving performance over the unmarked baseline.

**Multi-model comparison in a single interface:** Rather than deploying a single model, SenseCheck allows users to switch between three different approaches in real time and observe how predictions and explanations differ. This turns the app into a learning tool, not just a predictor.

**Custom explanation layer:** Each model is paired with a model-specific explanation function. For classical models, this required reverse-engineering the pipeline (vectorizer + classifier) to extract feature contributions and token signals. These explanations are filtered to remove uninformative stopwords and present only the most semantically meaningful signals.

**End-to-end fine-tuning:** DistilBERT was fine-tuned from scratch on the WiC task using the Hugging Face Trainer API, including hyperparameter tuning and final retraining on train + validation combined before test evaluation.

**Deployment:** The full system was packaged and deployed on Hugging Face Spaces with a Gradio interface, making it publicly accessible without any installation.

---

## 5. Limitations

**Subtle sense distinctions:** For words with closely related senses (e.g., *run* as jogging vs. running an errand), even the best model struggles. Human annotators sometimes disagree on these cases too.

**Short context:** When sentences are very short (e.g., "I saw the bat." vs. "She held the bat."), models have less context to reason from and are more likely to make errors.

**Classical models lack positional awareness:** Naive Bayes and Logistic Regression treat the entire input as a bag of tokens. They cannot tell whether the target word appears at the beginning or end of a sentence, or what immediately precedes or follows it.

**DistilBERT is not perfect:** Even at ~70% accuracy, DistilBERT is wrong roughly 30% of the time on this task. The WiC task remains an open challenge, and even larger models do not achieve perfect scores.

**Input quality affects output:** If users enter sentences where the target word does not naturally appear, or enters grammatically unusual input, model behavior is unpredictable.

**Template-based DistilBERT explanations:** The explanations for DistilBERT are rule-based templates rather than true interpretability. They convey the model's decision and confidence, but do not reflect internal attention weights or token-level reasoning.

**English only:** All models were trained on English text. Non-English input will produce meaningless results.

---

## 6. AI Tool Usage

AI coding assistance (GitHub Copilot / ChatGPT) was used during development for:
- Debugging Python environment dependency conflicts in Colab (numpy/scipy/sklearn version pinning)
- Generating boilerplate code for the Gradio interface layout
- Suggesting the `[TGT]...[/TGT]` marking approach for DistilBERT input

All core design decisions — task selection, model comparison structure, data splitting strategy, explanation design, and evaluation methodology — were made independently. All generated code was reviewed, tested, and adapted before inclusion.

---

## 7. Project Structure

```
.
├── app.py                  # Main Gradio application
├── User_Guide.md               # This user guide
├── requirements.txt        # Python dependencies
└── saved_models/
    ├── nb_wic_tuned.joblib           # Tuned Naive Bayes pipeline
    ├── lr_wic_tuned.joblib           # Tuned Logistic Regression pipeline
    ├── distilbert_wic_tuned/         # Fine-tuned DistilBERT model
    └── model_comparison_results.csv  # Final test results table
```

---

## 8. References

- Wang, A., et al. (2019). SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems. *NeurIPS 2019*.
- Pilehvar, M. T., & Camacho-Collados, J. (2019). WiC: the Word-in-Context Dataset for Evaluating Context-Sensitive Meaning Representations. *NAACL 2019*.
- Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv:1910.01108*.
