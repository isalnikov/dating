# Module 3: Retrieval Engine (ANN Candidate Generation)

## Goal
From millions of users, retrieve the top ~1000 most promising candidates per user in <20ms using Approximate Nearest Neighbor (ANN) search.

## Architecture

```
User Request (with filters)
        │
   ┌────▼────┐
   │ Filter  │  (age range, location radius, gender pref, dealbreakers)
   │ Layer   │
   └────┬────┘
        │
   ┌────▼────┐
   │ ANN     │  HNSW index over user_embeddings (128d)
   │ Search  │  → returns 2000 candidates
   └────┬────┘
        │
   ┌────▼────┐
   │ Re-rank │  Lightweight reciprocal score → Top 1000
   │         │
   └─────────┘
```

## Vector Database: Qdrant

### Why Qdrant
- HNSW index with payload filtering (filter before or after search)
- Built-in quantization (scalar or product quantization) for memory reduction
- gRPC + REST API, easy self-hosting
- Filterable by geo-radius, integer ranges, and keyword payloads

### Index Configuration
```yaml
index:
  type: hnsw
  m: 32                 # Connections per node (higher = recall, default 16)
  ef_construct: 512     # Build-time search width (default 200)
  full_scan_threshold: 10000  # Below this, scan full index

quantization:
  type: scalar          # FP32 → INT8, ~4x memory reduction
  always_ram: true

optimizer:
  memmap_threshold: 20000  # Keep hot segments in memory
```

## Filtering Strategy

### Hard Filters (pre-ANN)
Applied before vector search to reduce search space:

```json
{
  "must": [
    { "age": { "range": { "gte": 25, "lte": 40 } } },
    { "gender": { "match": { "value": "female" } } },
    { "location": { "geo_radius": { "lat": 55.75, "lon": 37.61, "radius": 50000 } } },
    { "dealbreakers": { "match": { "value": false } } }
  ]
}
```

### Soft Filters (post-ANN)
Applied during re-rank stage:
- Smoking preference match
- Education level match
- Has children / wants children compatibility
- Relationship type alignment

## Multi-Index Strategy

For different user segments, maintain separate HNSW indices for better recall:

```
index_region_moscow/     — geo-clustered, ~500K vectors
index_region_spb/        — geo-clustered, ~300K vectors
index_global/             — all users, for nomads
index_cold_start_psych/  — new users indexed by psychology only
```

## HNSW Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| M | 32 | 3x memory, but 99.5% recall@1000 |
| ef_construct | 512 | High build quality for production |
| ef_search | 256 | 99.5% recall at 1000 candidates |
| Distance | Cosine | Matches L2-normalized embeddings |

## Scaling

| Metric | Target | Design |
|--------|--------|--------|
| Users | 10M | Shard by geo-region |
| Embeddings | 10M × 128d × FP32 = 4.8 GB | ~1.2GB with INT8 quantization |
| QPS | 10000 | 8× Qdrant nodes, consistent hashing |
| P99 Latency | 20ms | gRPC + read from RAM |

## Cold Start Handling

### New User (no interaction data)
1. Compute embedding from profile text + demographics only → lowest quality
2. Insert into `cold_start_psych` index
3. Hybrid search: 50% ANN + 50% random exploration (Thompson Sampling for diversity)

### New User (after first session)
1. After 10+ swipes, compute behavioral embedding
2. Promote user to main index with full embedding
3. Reduce exploration to 20%

## Re-Rank Stage (Lightweight)

Filtered candidates (~1500) pass through a fast MLP:

```python
def fast_rerank(user_emb, candidate_emb, metadata):
    # Feature: element-wise product of embeddings
    interaction = user_emb * candidate_emb

    # Feature: metadata compatibility flags (6 binary features)
    meta_flags = compute_compatibility_flags(metadata)

    concat = torch.cat([interaction, meta_flags])
    score = fast_mlp(concat)  # single hidden layer (128 → 32 → 1)
    return score
```

This is ~100x faster than the full Reciprocal Scorer (Module 4) and runs on CPU.

## Fallback Strategies

| Failure Mode | Fallback |
|-------------|----------|
| Index miss (no candidates) | Fall back to geo-only + random populariy |
| Embedding unavailable | Pure metadata filter + random |
| Qdrant unavailable | Local Redis cache of top-1000 popular profiles per region |
| Filter too restrictive | Gradually relax filters (age ±5y, radius ×2) |

## Monitoring & Alerting

```promql
# Recall degradation
rate(vector_search_recall[1h]) < 0.95

# Index freshness
time_since_last_index_update > 3600

# Latency SLO breach
histogram_quantile(0.99, rate(hnsw_search_duration_seconds[5m])) > 0.02

# Empty result rate
rate(empty_search_results[5m]) / rate(total_searches[5m]) > 0.01
```
