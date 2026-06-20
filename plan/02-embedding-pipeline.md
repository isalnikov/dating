# Module 2: User Embedding Pipeline

## Goal
Transform all user data (profile text, images, psychology vector, behavior) into a unified dense embedding vector for fast similarity search.

## Architecture

```
Input Sources
    │
    ├── Profile Text ──→ Sentence-BERT ──→ text_emb (384d)
    │
    ├── Profile Images ──→ ViT Encoder ──→ image_emb (512d)
    │
    ├── Psychology Vector ──→ MLP Proj ──→ psy_emb (128d)
    │
    ├── Behavioral Features ──→ Embedding Layer ──→ beh_emb (64d)
    │
    └── Demographics ──→ Embedding Layer ──→ demo_emb (32d)
                              │
                         Feature Fusion
                         (Weighted Concat)
                              │
                         Projection Head
                         (MLP: 1120 → 512 → 128)
                              │
                        user_embedding (128d)
```

## Components

### 1. Text Encoder
- **Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Output:** 384-dimensional
- **Inputs:** bio, prompt answers, interests as free-text
- **Preprocessing:** language detection → translate to English → tokenize

### 2. Image Encoder
- **Model:** ViT-B/16 (Vision Transformer), fine-tuned on profile photos
- **Output:** 512-dimensional
- **Pretraining task:** "Which profile attracted more right-swipes?" (pairwise ranking)
- **Note:** Image embeddings used for visual preference modeling, NOT attractiveness scoring

### 3. Psychology Encoder
- **Input:** 192-dim psychology vector from Module 1
- **Projection:** 2-layer MLP (192 → 128 → 128) with LayerNorm + ReLU

### 4. Behavioral Embeddings
- **Input features:**
  - Swipe pattern: right-ratio, time-per-profile, time-of-day
  - Chat style: message length, response time, emoji usage, initiation rate
  - Activity: sessions/day, profiles viewed/session, match rate
- **Encoder:** Learned embedding table + dense layer → 64d

### 5. Demographic Embeddings
- **Input features:** age, gender, location (geohash), education, occupation
- **Encoder:** Learned embedding lookup + concat + dense → 32d

### 6. Feature Fusion
```
fused = concat([text_emb, image_emb, psy_emb, beh_emb, demo_emb])
       → Linear(1120, 512) → BatchNorm → ReLU → Dropout(0.2)
       → Linear(512, 128) → Normalize(L2)
```

L2 normalization ensures embeddings lie on the unit hypersphere — cosine similarity becomes dot product.

## Training

### Contrastive Loss (Multi-Similarity Loss)
```
L = 1/|B| * Σ log(1 + Σ exp(α*(s_ij - λ)) * Σ exp(β*(λ - s_ik)))
```

Where:
- `s_ij` = similarity of positive pairs (users who matched AND chatted >5 messages)
- `s_ik` = similarity of negative pairs (left-swipe or no match)
- `α`, `β`, `λ` = hyperparameters controlling mining difficulty

### Training Data
- **Positives:** Pairs that resulted in match + conversation + in-person date
- **Negatives:** Pairs where one user left-swiped or no match after 3 days
- **Hard negatives:** Profiles shown but not selected (impression data)

## Inference Pipeline

```python
def compute_embedding(user_id: UUID) -> np.ndarray:
    profile = load_user_profile(user_id)
    text_emb = text_encoder(profile.text_features)
    image_emb = image_encoder(profile.images)
    psy_emb = psy_encoder(profile.psychology_vector)
    beh_emb = beh_encoder(profile.behavioral_features)
    demo_emb = demo_encoder(profile.demographics)
    fused = concat([text_emb, image_emb, psy_emb, beh_emb, demo_emb])
    embedding = projection_head(fused)
    save_to_vector_db(user_id, embedding)
    return embedding
```

## Performance Requirements
- Latency: <50ms per embedding (batch: <10ms)
- Update frequency: on profile change + daily refresh for behavioral embedding
- Embedding dimension: 128 (HNSW optimal range: 64-256)

## Storage
- **Online:** Qdrant (in-memory + disk HNSW index)
- **Offline:** S3/GCS parquet files for retraining
- **Embedding versioning:** Each embedding tagged with model_version

## Monitoring
- Embedding drift tracking via average cosine similarity to last week's embeddings
- PCA projection dashboard for visual cluster health
- Recall@K on held-out interaction data
