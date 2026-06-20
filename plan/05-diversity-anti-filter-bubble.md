# Module 5: Diversity & Anti-Filter-Bubble

## Goal
Prevent echo chamber effect, ensure serendipity, and keep the feed fresh by balancing relevance with diversity and exploration.

## Problem
Without diversity control, the algorithm converges to showing only the "most likely to be liked" profiles — creating a filter bubble where users see only one archetype, leading to burnout and churn.

## Solution: Multi-Objective Reranking

After the Reciprocal Scorer produces Top-1000 candidates, the Diversity Engine re-ranks to produce the final Top-10 (daily stack) or single next candidate.

```
Candidates (1000)
    │
    ├── MMR Score ───────┐
    │                     │
    ├── Exploration Bonus ─┤── Weighted Linear Combination → Final Order
    │                     │
    ├── Fairness Constraint ┤
    │                     │
    └── Fatigue Penalty ──┘
```

## 1. Maximum Marginal Relevance (MMR)

```python
def mmr(query_emb, candidates, lambda_mmr=0.5):
    selected = []
    remaining = list(candidates)

    while len(selected) < K:
        scores = []
        for c in remaining:
            relevance = c.reciprocal_score
            similarity = max(cosine_sim(c.embedding, s.embedding) for s in selected) if selected else 0
            mmr_score = lambda_mmr * relevance - (1 - lambda_mmr) * similarity
            scores.append(mmr_score)

        best_idx = argmax(scores)
        selected.append(remaining.pop(best_idx))

    return selected
```

- `lambda_mmr = 0.5` balances relevance vs diversity
- Embedding-based similarity ensures visual/psychological diversity, not just metadata

## 2. Exploration Bonus (Thompson Sampling)

Each user has a latent "exploration model" — a Beta distribution per cluster:

```python
# User has N clusters of profiles they've seen
# For each cluster, track:
alpha = n_positive   # right-swipes
beta  = n_negative   # left-swipes

# Thompson Sampling score for candidate from cluster k
exploration_score = sample_from(Beta(alpha[k] + 1, beta[k] + 1))
# Low = this cluster is saturated, explore elsewhere
```

### Cluster Definition
- **Content clusters:** K-means (K=100) on user embeddings
- **Mapped per request:** assign each candidate to nearest cluster

### Implementation
```python
def exploration_bonus(candidate_cluster, user_history):
    alpha, beta = user_history.clusters[candidate_cluster]
    # Thompson sample — high uncertainty = high bonus
    sample = np.random.beta(alpha + 1, beta + 1)
    # Convert to bonus in [0, 0.3]
    bonus = (1 - sample) * 0.3  # unexplored clusters get bonus
    return bonus
```

## 3. Fairness Constraint

Ensure demographic groups are proportionally represented in recommendations (see Module 7 for full framework):

```python
def fairness_bonus(candidate, user, demographics_stats):
    group = candidate.demographic_group
    exposure_rate = demographics_stats.current_exposure[group]
    target_rate = demographics_stats.population_rate[group]

    # If group is underrepresented, boost
    if exposure_rate < target_rate * 0.5:
        return 0.05
    return 0.0
```

## 4. Fatigue Penalty

Reduce score for recently shown profiles to prevent stale feed:

```python
def fatigue_penalty(candidate_id, user_view_history):
    hours_since_shown = user_view_history.last_shown[candidate_id]
    if hours_since_shown < 24:
        return -0.15  # penalty
    elif hours_since_shown < 72:
        return -0.05
    return 0.0
```

## 5. Final Score

```python
def final_score(candidate, user):
    reciprocal = candidate.reciprocal_score
    diversity = mmr_score(candidate, selected)
    exploration = exploration_bonus(candidate.cluster, user)
    fairness = fairness_bonus(candidate, user, stats)
    fatigue = fatigue_penalty(candidate.id, user)

    score = (
        0.50 * reciprocal +
        0.25 * diversity +
        0.15 * exploration +
        0.05 * fairness +
        0.05 * fatigue
    )
    return score
```

## Guardrails

| Rule | Hard Cap | Logic |
|------|----------|-------|
| Max from same cluster | 30% of daily stack | After 10 profiles, enforce |
| Min distinct archetypes | 3 per 10 profiles | Personality-type diversity |
| Min geographic spread | 5km | Within city, avoid same street |
| New users boost | +20% weight to discovery | First 50 swipes |
| Re-shown profiles | 1 per 50 max | Full rotation required |

## Monitoring Metrics

| Metric | Target | Alert If |
|--------|--------|----------|
| Filter bubble index | <0.3 | >0.5 |
| (variance of suggested clusters / total variance) | | |
| Exploration rate | 10-20% of stack | <5% |
| User satisfaction by cluster | Within 10% of mean | Cluster >2σ below mean |
| Daily unique profiles shown | >200 | <150 |

## Cold Start / New Users
- First 50 swipes: lambda_mmr = 0.3 (more diversity)
- Exploration bonus increased by 2x
- Show profiles from all major clusters at least once
