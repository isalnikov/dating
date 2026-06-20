# Module 4: Reciprocal Scorer

## Goal
Score the mutual compatibility between two users. Unlike traditional recommenders (item→user), this is **two-sided**: User A must like B AND User B must like A with high probability.

## Core Principle

```
ReciprocalScore(A, B) = α * P(B ↔ likes ↔ A) + β * LongTermFit(A, B) + γ * ConversationPotential(A, B)
```

Where `P(B likes A)` is predicted from the model, not assumed symmetrical.

## Architecture

```
                          ┌──────────────────────┐
                          │  User A Full Profile  │
                          │  (emb, psycho, beh)   │
                          └──────────┬───────────┘
                                     │
                ┌────────────────────┼────────────────────┐
                │                    │                    │
         ┌──────▼───────┐   ┌───────▼───────┐   ┌───────▼───────┐
         │ Attraction    │   │ Conversation  │   │ Long-Term     │
         │ Predictor     │   │ Quality Pred  │   │ Fit Predictor │
         │ (A→B)         │   │ (A, B)        │   │ (A, B)        │
         └──────┬───────┘   └───────┬───────┘   └───────┬───────┘
                │                    │                    │
         ┌──────▼────────────────────▼────────────────────▼───────┐
         │                Reciprocal Scoring Layer               │
         │         MLP: Concat(A_emb, B_emb, features) → score   │
         └────────────────────────┬──────────────────────────────┘
                                  │
                           ┌──────▼──────┐
                           │  Final      │
                           │  Score      │
                           │  [0, 1]     │
                           └─────────────┘
```

## Sub-Models

### 1. Attraction Predictor (A→B)
Predicts probability User A will right-swipe User B.

**Features:**
- Cosine similarity of user embeddings (emb_A · emb_B)
- Element-wise product vector (emb_A ⊙ emb_B)
- Absolute difference vector |emb_A - emb_B|
- Attraction bias: average swipe-right rate of A
- Desirability bias: average right-swipe-rate-received of B
- Visual preference match: B's image embedding vs A's learned visual preference

**Model:** MLP (concat → 256 → 128 → 1, sigmoid)

**Training signal:** Implicit — swipe right = 1, swipe left = 0. Over 10M+ samples.

### 2. Conversation Quality Predictor
Predicts if a match will lead to meaningful conversation (>5 messages exchanged).

**Features:**
- Mutual prompt interest: similarity of prompt answers
- Communication style compatibility (from psych profile)
- Initiation probability (who sends first? both?)
- Timezone/convenience features

**Model:** Gradient Boosted Trees (LightGBM) — interpretable, fast

### 3. Long-Term Fit Predictor
Predicts relationship satisfaction & duration (feedback from Module 6).

**Features:**
- Psychological compatibility score (Module 1)
- Life goals alignment
- Age gap, education gap, distance
- Past relationship patterns

**Model:** LightGBM (regression to satisfaction score 1-10)

## Reciprocal Score Computation

```python
def reciprocal_score(user_a, user_b):
    # Attraction — both directions
    p_a_likes_b = attraction_model(user_a, user_b)
    p_b_likes_a = attraction_model(user_b, user_a)

    # Reciprocal attraction: product (AND) with uncertainty penalty
    attraction = p_a_likes_b * p_b_likes_a
    confidence_penalty = 1 - abs(p_a_likes_b - p_b_likes_a)
    adjusted_attraction = attraction * confidence_penalty

    # Conversation potential
    conv_score = conversation_model(user_a, user_b)

    # Long-term fit
    lt_score = longterm_model(user_a, user_b)

    # Weighted combination
    score = (0.50 * adjusted_attraction +
             0.25 * conv_score +
             0.25 * lt_score)

    return clip(score, 0.0, 1.0)
```

## Training Strategy

### Data Pipeline
```sql
-- Positive examples (strong signal)
SELECT a.user_id, b.user_id, 1.0 AS label
FROM matches m
JOIN dated_pairs d ON m.pair_id = d.pair_id  -- confirmed in-person date
WHERE d.relationship_duration_days > 90        -- lasted 3+ months

-- Weak positive examples
SELECT a.user_id, b.user_id, 0.6 AS label
FROM matches m
WHERE message_count > 10 AND date_confirmed = true

-- Negative examples
SELECT a.user_id, b.user_id, 0.0 AS label
FROM swipes
WHERE action = 'left'

-- Hard negatives (impression, no match)
SELECT a.user_id, b.user_id, 0.01 AS label
FROM impressions i
LEFT JOIN matches m ON i.pair_id = m.pair_id
WHERE m.pair_id IS NULL
```

### Loss Function
Combined pointwise (BCE) + pairwise (RankNet):

```
L = BCE(y_true, y_pred) + λ * RankNet_hinge(y_pred_i, y_pred_j)
```

This optimizes both absolute score accuracy AND relative ordering.

## Inference Optimization

| Model | Inference Time | Frequency | Hardware |
|-------|---------------|-----------|----------|
| Attraction Predictor | <0.5ms | Per candidate | GPU batch |
| Conversation Model | <0.1ms | Per candidate | CPU |
| Long-Term Fit | <0.1ms | Per candidate | CPU |
| **Total (1000 candidates)** | **~700ms** | Per request | Batching |

### Precomputation Strategy
For frequently scored pairs (>3 impressions in 24h), cache reciprocal score in Redis with TTL=24h.

## Cold Start (No Interaction History)

| Scenario | Strategy |
|----------|----------|
| New User A, existing B | Use demographic/psych similarity as attraction proxy |
| Both new | Default attraction = population mean (0.3) with high exploration bonus |
| New profile B | Score based on text+image embedding similarity only |

## Output Schema

```protobuf
message ReciprocalScore {
    string candidate_user_id = 1;
    float attraction_score = 2;      // [0, 1]
    float conversation_score = 3;    // [0, 1]
    float longterm_score = 4;        // [0, 1]
    float reciprocal_score = 5;      // [0, 1] — final
    float exploration_bonus = 6;     // added for diversity
    string score_version = 7;        // model version tag
}
```
