# Generative Recommendation System: Project Documentation

A from-scratch PyTorch implementation of a **TIGER-style generative recommender** trained on the Amazon Beauty (5-core) dataset. Most recommenders score every item in the catalog. This one gives each item a short **semantic ID** (4 discrete tokens) and trains a GPT-style transformer to *generate* the semantic ID of a user's next item, one token at a time. A trie-constrained beam search makes sure every generated ID belongs to a real item.

Everything here is hand-built: the residual quantizer, the RQ-VAE, causal self-attention, the trie and beam search. No `nn.TransformerDecoder` and no recsys libraries. Training runs on Apple Silicon (MPS) and falls back to CPU.

---

## 1. Pipeline at a glance

```
 Amazon Beauty reviews + metadata
            │
 Phase 0    ▼  data/embeddings.py        item text  ──MiniLM──▶  384-d embedding per item
            ▼  data/sequences.py         reviews    ──────────▶  chronological item history per user
            │
 Phase 1    ▼  tokenizer/train_rqvae.py  embedding  ──RQ-VAE──▶  (c1, c2, c3) + collision counter
            │                                                     = 4-token semantic ID per item
 Phase 2    ▼  vocab.py                  local codes ─────────▶  global token ids (one shared vocab)
            ▼  data/build_token_sequences.py   history ───────▶  [BOS] item [SEP] item ... (tokens)
            ▼  model/train_model.py      decoder-only transformer, next-token cross-entropy
            │
 Phase 3    ▼  inference/trie.py         prefix trie of all valid semantic IDs
            ▼  inference/beam_search.py  constrained beam search ──▶  top-K recommended items
            │
 Phase 4    ▼  evaluate.py               batched beam search in parts ──▶  Recall@K / NDCG@K
```

## 2. Dataset (current build)

| | |
|---|---|
| Source | `data/raw/reviews_Beauty_5.json.gz`, `data/raw/meta_Beauty.json.gz` (Amazon 2014, McAuley) |
| Items with embeddings / semantic IDs | **12,101** |
| Users kept (≥ 5 interactions) | **22,363** |
| Interactions | **198,502** (median 6 per user) |
| Split | Leave-one-out per user: last item is **test**, second-to-last is **val**, the rest is **train** |

The split is applied when the data is loaded, not stored on disk. `user_sequences.pkl` holds each user's full chronological list.

---

## 3. Components

### Phase 0: Data preparation (`data/`)

**`data/embeddings.py`** builds one text "sentence" per item (`Title: … . Brand: … . Categories: … . Price: …`) from the metadata. It keeps only items that appear in the 5-core reviews and encodes the sentences with `all-MiniLM-L6-v2` (sentence-transformers).
- Output: `data/item_embeddings.pt` `(N, 384)`, `data/item_id_maps.pkl` (`asin_to_idx`, `idx_to_asin`).
- Row *i* of the embedding tensor is item index *i*, and every later stage uses this same index.

**`data/sequences.py`** streams the reviews and groups `(timestamp, asin)` by `reviewerID`. It sorts each user's reviews oldest to newest, maps ASINs to item indices, and drops users with fewer than 5 items.
- Output: `data/user_sequences.pkl`, `{reviewerID: [item_idx, ...]}`.

`data/download.py` is an empty placeholder. The raw files were placed in `data/raw/` by hand.

### Phase 1: Semantic-ID tokenizer (`tokenizer/`)

**`tokenizer/quantizer.py`**, `ResidualQuantizer`: 3 codebooks × 256 centroids × 256 dims (each codebook is an `nn.Embedding`).
- At each stage it snaps the *residual* to its nearest centroid (`cdist` + `argmin`), adds that centroid to `z_q`, and subtracts it from the residual.
- Loss = codebook loss + β·commitment loss (β = 0.25).
- A straight-through estimator (`z + (z_q - z).detach()`) lets gradients pass through the `argmin`.

**`tokenizer/rqvae.py`**, `RQVAE`: encoder `384 → 512 → 256`, then the quantizer, then decoder `256 → 512 → 384`.
- Loss = reconstruction MSE + VQ loss.
- `init_codebooks_kmeans()` seeds each codebook with k-means centroids fitted stage by stage on the residuals, so no code starts out dead. This runs on CPU with scikit-learn **before** the model moves to MPS.
- `get_codes(x)` returns the 3 codes for each item.

**`tokenizer/train_rqvae.py`** trains the RQ-VAE on L2-normalised embeddings: AdamW, lr 1e-3, 100 epochs, batch 512.
- It logs codebook usage every 10 epochs and **revives dead codes** every 20 epochs by resetting them onto random real residuals.
- It then appends a 4th **collision counter** token (0, 1, 2, … among items that share the same 3-code prefix), which makes every ID unique. The largest bucket in the current build is 15 items (counter 0–14).
- Output: `checkpoints/rqvae.pt`, `data/item_semantic_ids.pt` `(N, 4)` (raw local codes).

### Phase 2: Vocabulary, sequences and the transformer

**`vocab.py`** is the single source of truth for mapping tokens to ids. Each level gets its own slice of one shared vocabulary, so code 5 in codebook 1 and code 5 in codebook 2 have different ids:

| Level | Range | Offset |
|---|---|---|
| Codebook 1 | 0–255 | 0 |
| Codebook 2 | 256–511 | 256 |
| Codebook 3 | 512–767 | 512 |
| Collision counter | 768–782 | 768 |
| `PAD` / `BOS` / `SEP` | 783 / 784 / 785 | |
| **VOCAB_SIZE** | **786** | |

Helpers: `item_to_tokens(sem_id)` converts a semantic ID to its 4 global ids, and `token_level(tok)` reports a token's level (for debugging).

**`data/build_token_sequences.py`** flattens each user's **train** history (`history[:-2]`) into `[BOS] i₁ [SEP] i₂ [SEP] … iₖ`. Each item is 4 tokens, so *k* items take 5*k* tokens. Histories longer than 200 tokens keep only the most recent 40 items. The script asserts that the codes are raw (not already offset) and that every token is in range.
- Output: `data/train_token_sequences.pkl` (`user_ids`, `sequences`).

**`model/transformer.py`**, `RecTransformer`: a decoder-only, GPT-style model written from scratch.
- `d_model` 128, 4 heads, 4 layers, FFN ×4 with GELU, dropout 0.1, max length 200.
- Learned positional embeddings, pre-norm residual blocks, a causal mask stored as a registered buffer, and **weight tying** between the token embedding and the output head.
- About **0.92M parameters**.
- Running the file as a script performs a smoke test: it checks output shapes and that the causal mask does not leak future tokens.

**`model/train_model.py`** handles training.
- **Train loss:** dense next-token cross-entropy over all non-PAD positions, with teacher forcing.
- **Val loss:** cross-entropy on *only* the 4 tokens of the held-out val item, given the train history. This is a cheap proxy for next-item accuracy.
- **Optimisation:** AdamW (lr 1e-3, weight decay 0.01), 3% linear warmup then cosine decay, gradient clipping at 1.0, batch 64, 100 epochs.
- **Checkpoints:** `model_best.pt` (lowest val loss), `model_epoch{10,20,…}.pt` (which also store optimizer and scheduler state), and `model_final.pt`.

### Phase 3: Constrained generation (`inference/`)

**`inference/trie.py`**, `SemanticIDTrie`: a prefix trie over all 12,101 items' 4 global token ids.
- `get_valid_tokens(prefix)` lists the legal next tokens. `get_item(tokens)` maps a full path to its item index.
- Running it as a script checks that every item round-trips, that each depth's tokens fall in the right vocab range, the fan-out at each depth, and that dead prefixes return nothing.

**`inference/beam_search.py`** generates recommendations.
- `build_context(history)` builds `[BOS] item [SEP] … item [SEP]`. It keeps the most recent 39 items so the 4 decoded tokens still fit within 200.
- `beam_search(model, context, trie, beam_width=50)` decodes 4 steps. At each step it masks illegal tokens to `-inf` *before* applying `log_softmax`, so probability is renormalised over legal tokens only and forced steps cost nothing. It accumulates log-probs and keeps the top beams.
- It returns `[(item_idx, log_prob), …]`, sorted best first.
- `load_model()` loads `checkpoints/model_best.pt` and switches the model to `eval()`.
- Running it as a script performs a quick test: for the first 20 users it predicts the **test** item from train+val history and reports the target's rank in the top 50, along with the time per user.

---

## 4. How to run

From the project root, with the venv active (`source .venv/bin/activate`):

```bash
pip install -r requirements.txt
```

Then run each step in order:

```bash
python data/embeddings.py                  # Phase 0: item embeddings + id maps
python data/sequences.py                   # Phase 0: user histories
python tokenizer/train_rqvae.py            # Phase 1: RQ-VAE + semantic IDs
python -m data.build_token_sequences       # Phase 2: flattened token sequences
python -m model.transformer                # Phase 2: smoke test (optional)
python -m model.train_model                # Phase 2: train the transformer
python -m inference.trie                   # Phase 3: trie sanity checks
python -m inference.beam_search            # Phase 3: top-50 recs for 20 users
```

Scripts that `import vocab` must be run with `python -m …` from the root so the imports resolve.

## 5. Artifacts (git-ignored)

| File | Produced by |
|---|---|
| `data/item_embeddings.pt`, `data/item_id_maps.pkl` | `embeddings.py` |
| `data/user_sequences.pkl` | `sequences.py` |
| `checkpoints/rqvae.pt`, `data/item_semantic_ids.pt` | `train_rqvae.py` |
| `data/train_token_sequences.pkl` | `build_token_sequences.py` |
| `checkpoints/model_*.pt` | `train_model.py` |

## 6. Current status and next steps

- **Done:** Phases 0–3. The data pipeline, RQ-VAE tokenizer, transformer and constrained beam search are all implemented and trained. The best checkpoint is from **epoch 38, with val loss 2.132**.
- **Phase 4 (`evaluate.py`):** batched beam search (verified identical to one-user-at-a-time search on 100 users), run in parts. Each part saves per-user ranks to `results/ranks_<split>_partNNN_ofNNN.json`; `--combine` merges all parts into `results/<split>_metrics.json`. A full test run takes about 8 minutes on Apple Silicon (MPS). Usage is in the file's docstring.
- **Not yet implemented:**
  - `config.py`: centralise the hyperparameters that are currently repeated across scripts.
  - `data/download.py`
- **Worth knowing:**
  - The highest epoch checkpoint on disk is `model_epoch50.pt`, and `model_final.pt` reports epoch 1. That suggests the 100-epoch run was stopped early and `model_final.pt` was overwritten by a later short run. Use `model_best.pt`.
  - `check.py` is a scratch script for inspecting `user_sequences.pkl`.
- **Learning notes:** `pytorch_notes/` lists every PyTorch API this repo uses, with links to the lines where each one appears.
