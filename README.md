# NLP & Vision Embeddings – Homework (Text Classification)

This project builds an **end‑to‑end Persian text‑classification pipeline** from a real dataset to a ready‑to‑use inference class. It compares a **rule‑based baseline** with a **modern embedding + ML** approach, and includes **embedding visualization** (PCA / t‑SNE / UMAP). The work is implemented in a single Jupyter notebook:

- `NLP_Vision_Embeddings_Tutorial_(HW).ipynb`

> Dataset: **Digikala Magazine** (Persian), loaded from Hugging Face (`MCINext/digikala-magazine`).  
> Embedding model: **BAAI/bge‑m3** (sentence embeddings).

---

##  What this project does

1. **Load & preprocess** the Digikala Magazine dataset (train/validation/test).
2. **Encode labels** with `LabelEncoder` (fit only on train → avoid leakage).
3. **Rule‑based baseline**:
   - Auto‑extract top keywords per category from the training set.
   - Classify a text by counting keyword matches across category dictionaries.
4. **Embedding model**: `BAAI/bge-m3` via Hugging Face `transformers`.
   - Batched tokenization, pooled sentence embeddings (CLS for bge‑m3, mean‑pool fallback).
5. **Visualize embeddings** (on a stratified sample): PCA, t‑SNE, UMAP.
6. **Train & evaluate classic ML classifiers** on embeddings:
   - **Random Forest**
   - **K‑Nearest Neighbors**
   - **SVM (RBF kernel)**
   - Reports with `sklearn.metrics.classification_report`.
7. **Inference pipeline**: a reusable `TextClassifier` class that:
   - Takes raw Persian text → embedding → ML model → **category name**.
   - Example predictions for two sample sentences are included.

---

##  Dataset

- Source: **Hugging Face** → `MCINext/digikala-magazine`
- Splits: `train`, `validation`, `test`
- Typical columns used:
  - `text` (article content – used as features)
  - `label` (string category)
- The notebook converts splits to pandas DataFrames and builds:
  - `X_train_text`, `y_train`
  - `X_valid_text`, `y_valid`
  - `X_test_text`,  `y_test`

> **Note:** `LabelEncoder` is fit **only** on the `train` labels and then applied to validation/test to avoid leakage.

---

##  Requirements

These packages are installed at the top of the notebook:

- `transformers`
- `datasets`
- `torch`
- `scikit-learn`
- `matplotlib`
- `Pillow`
- `insightface` + `onnxruntime` (installed but not required for the text task)
- `umap-learn`
- `plotly`
- `sentencepiece`
- `accelerate`

You can reproduce the environment with:

```bash
# (Optional) create & activate a clean environment
conda create -n nlp-embeddings python=3.10 -y
conda activate nlp-embeddings

# install CPU PyTorch (or choose cuda version from pytorch.org if you have a GPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# project dependencies
pip install transformers datasets scikit-learn matplotlib pillow umap-learn plotly sentencepiece accelerate
# optional (installed in the notebook but not required here)
pip install insightface onnxruntime
```

If you have an NVIDIA GPU:
```bash
# Example: CUDA 12.1 wheels (check pytorch.org for your setup)
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Quickstart

1. **Open the notebook** in Jupyter / VS Code and run cells top‑to‑bottom.
2. The notebook will:
   - Download the dataset, fit label encoder.
   - Train a **rule‑based baseline**.
   - Download `BAAI/bge-m3` and generate **embeddings** for train/valid/test.
   - **Visualize** a stratified sample of the training embeddings with PCA / t‑SNE / UMAP.
   - Train **Random Forest**, **KNN**, and **SVM** on embeddings.
   - Print **classification reports** on the test set.
   - Build a **`TextClassifier`** inference object and run two Persian examples.

> Tip: If you’re short on time or memory, lower the batch size for embedding generation and/or subsample for visualization.

---

## Models & Evaluation

**Embedding model**: `BAAI/bge-m3`  
Pooling logic:
- If model name contains `bge-m3` → use **CLS token** embedding.
- Otherwise → **mean pooling** over token embeddings (mask‑aware).

**Classifiers trained on embeddings:**
- **RandomForestClassifier**
- **KNeighborsClassifier**
- **SVC (RBF)**

**Metrics**:
- `sklearn.metrics.classification_report` (precision, recall, f1-score, support).

> The notebook also demonstrates visualization to sanity‑check cluster separability between categories.

---

## Inference Pipeline (Example)

After training (e.g., with the Random Forest), the notebook builds:

```python
inference_pipeline = TextClassifier(classify_model, classify_tokenizer, rf_classifier, id_to_label)

print(inference_pipeline.predict("این بهترین گوشی هوشمندی است که تا به حال داشته ام"))
# → e.g., "digital" (example category name)

print(inference_pipeline.predict("دستور پخت کیک شکلاتی بسیار آسان بود"))
# → e.g., "cooking" (example category name)
```

Where:
- `classify_model` / `classify_tokenizer` = `BAAI/bge-m3` from Hugging Face
- `rf_classifier` = trained `RandomForestClassifier`
- `id_to_label` = dict mapping numeric label IDs back to original string labels

---

##  Rule‑Based Baseline (Keywords)

- Build **keyword dictionaries per category** from **training texts** only.
- Tokenize by whitespace, drop Persian stop‑words.
- For a new text, count keyword matches for each category and pick the max.
- If no keywords match → return `"Uncategorized"`.

This baseline establishes a **non‑neural** reference to compare with the embedding+ML approach.

---

## Embedding Visualization

- **PCA** (fast linear projection)
- **t‑SNE** (non‑linear manifold)
- **UMAP** (non‑linear manifold)

> The notebook uses a **stratified sample** for speed; running t‑SNE/UMAP on all points can be slow.

---

##  Known issues & TODOs

- In the SVM section there is a small code typo around prediction assignment (a duplicated `fit` and `y_pred_svm = None` left in the same line).  
  **Fix:** replace that part with:
  ```python
  svm_classifier.fit(X_train_embeddings, y_train)
  y_pred_svm = svm_classifier.predict(X_test_embeddings)
  print(classification_report(y_test, y_pred_svm, target_names=label_encoder.classes_))
  ```
- Make sure your environment has enough RAM/GPU memory for embedding generation. Lower `batch_size` if needed.
- If you change the embedding model, adjust the pooling logic if CLS/mean pooling differs for that model.

---

##  Repo structure (suggested)

```
.
├─ README.md
├─ NLP_Vision_Embeddings_Tutorial_(HW).ipynb
```

---

##  Acknowledgements

- **Dataset**: Digikala Magazine via Hugging Face (`MCINext/digikala-magazine`).
- **Embeddings**: `BAAI/bge-m3`.  
- Built with `transformers`, `datasets`, `scikit‑learn`, `torch`, `umap‑learn`, `plotly`.
