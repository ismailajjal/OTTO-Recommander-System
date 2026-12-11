# OTTO – Multi-Objective Recommender System (`SASRec Multi-Task`)

![Graphical Abstract](architecture/architecture.png)

> **100% Deep Learning Sequential Recommender System** built for the [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recsys) Kaggle competition.  

---

## 1. Overview & Problem Formulation

In e-commerce session-based recommendation, user intent evolves dynamically across **clicks**, **cart additions**, and **orders**. Rather than relying on hand-crafted co-visitation heuristics, this project implements an end-to-end **Causal Multi-Task Transformer (`SASRecMultiTask`)** trained on **10.26M user sessions** to predict the top-20 next items for each objective simultaneously.

The official competition metric is weighted **Recall@20**:

$$\text{Score} = 0.10 \cdot \text{Recall@20}_{\text{clicks}} + 0.30 \cdot \text{Recall@20}_{\text{carts}} + 0.60 \cdot \text{Recall@20}_{\text{orders}}$$

---

## 2. End-to-End Architecture & Key Design Choices

1. **Leak-Free Temporal Validation (`Notebook 01`)**
   * Strict chronological split: **Weeks 1–3** (`163.9M` events) for training, **Week 4** (`52.8M` events, `540,594` sessions) for local validation.
2. **Vocabulary Filtering & Sequential Encoding (`Notebook 02`)**
   * Items appearing at least `MIN_COUNT = 20` times are retained (`777,320` items including index `0` reserved for `PAD`), covering **94.37%** of all interactions.
   * **Right-aligned sequences (`L = 50`, Left-Padding):** pads zeros on the left so the most recent user action always sits at index `-1`.
   * **Action Type Shift (`+1`):** maps `0=PAD`, `1=click`, `2=cart`, `3=order`.
   * **Cold-Start Fallback (`top_pop`):** sessions containing 100% out-of-vocabulary items automatically fall back to the top-20 most popular items.
3. **Multi-Task Causal Transformer (`Notebook 03` — `99.95M` Parameters)**
   * **Triple Embedding (`d = 128`):** sums `Item Embedding` (`777,320 × 128`), `Type Embedding` (`4 × 128`), and learned `Positional Embedding` (`50 × 128`), followed by `Dropout(0.2)` and `LayerNorm`.
   * **Causal Backbone:** 2-layer Pre-LN `TransformerEncoder` (`4` attention heads × `32d`, `FFN = 512d`, `GELU`) with an upper-triangular causal mask.
   * **Three Task-Specific Heads:** $L_2$-normalized linear projections ($\mathbf{u}_{\text{click}}, \mathbf{u}_{\text{cart}}, \mathbf{u}_{\text{order}}$) operating on the final hidden state $\mathbf{h}_{\text{session}} = \mathbf{H}^{(2)}[:, -1, :]$.
   * **Training Objective:** Contrastive **InfoNCE (Sampled Softmax)** with In-Batch Negatives, **LogQ popularity bias correction**, **70% Random Cut Augmentation**, and task loss weights `{click: 1.0, cart: 3.0, order: 6.0}` trained in mixed precision (`fp16`) on **Dual NVIDIA T4 GPUs** (`Loss: 9.18 -> 3.41`).
4. **GPU Vector Retrieval & Inference (`Notebook 04`)**
   * Full-catalog cosine similarity search (`fp16` matrix multiplication over `777,320` items) combined with a recurrence bonus (`HIST_BOOST`) for items already interacted with in the session.
   * Generates `5,015,409` predictions (`1,671,803` test sessions × 3 targets) in **437 seconds** on a single T4 GPU.

---

## 3. Experimental Results (`Recall@20`)

| Model / Evaluation Split | `clicks` (10%) | `carts` (30%) | `orders` (60%) | **Weighted Global Score** |
| :--- | :---: | :---: | :---: | :---: |
| **Heuristic Baseline v1 (Local Val)** | `0.3267` | `0.3120` | **`0.5813`** | `0.4751` |
| **`SASRecMultiTask` (Local Val — 540k sessions)** | **`0.4246`** (+30.0%) | **`0.3402`** (+9.0%) | `0.5669` | **`0.4846`** (+0.0095) |
| **`SASRecMultiTask` (Kaggle Public Leaderboard)** | — | — | — | **`0.48935`** |
| **`SASRecMultiTask` (Kaggle Private Leaderboard)** | — | — | — | **`0.48905`** (+0.0140) |

---

## 4. Repository Structure

```text
├── architecture/         # TikZ source, high-res Graphical Abstract, and Kaggle submission screenshot
├── notebooks/      # Reproducible Kaggle notebooks (01 to 04, with executed outputs)
```

## 5. How to Reproduce

1. Download the memory-optimized OTTO dataset (`otto-full-optimized-memory-footprint`) on Kaggle.
2. Run notebooks `01` through `04` sequentially on a **GPU T4 x 2** runtime (`30 GB RAM`, `32 GB VRAM`).
3. `04_OTTO_Eval_and_Submission.ipynb` outputs local validation metrics and writes `/kaggle/working/submission.csv`.
