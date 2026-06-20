# Architecture Overview: 98% Matching Algorithm

## System Philosophy

This is not a single algorithm — it's a **multi-stage decision system** where each stage solves a specific sub-problem with the right tool.

## The 98% Claim

The claim "98% accuracy in finding the perfect match" requires careful definition:

```
accuracy = P(relationship lasts >6 months | algorithm matched them)
```

Achieving this requires:
1. **Not just matching on interests** — deeper psychological alignment (Module 1)
2. **Learning from behavior** — what users DO matters more than what they SAY (Module 2)
3. **Two-sided matching** — mutual attraction is non-negotiable (Module 4)
4. **Breaking echo chambers** — the best match may not look like your last 50 swipes (Module 5)
5. **Closing the loop** — the system learns from actual relationship outcomes (Module 6)

## System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                              │
│  Mobile App (iOS/Android) / Web                                  │
└──────────────────────────┬───────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────┐
│                        API LAYER                                  │
│  FastAPI Gateway → Auth → Rate Limit → Request Validation        │
└──┬───────────────────────┬───────────────────────┬───────────────┘
   │                       │                       │
┌──▼──────────────┐ ┌──────▼────────────┐ ┌───────▼──────────────┐
│  Search &       │ │  User Profile     │ │  Chat & Events       │
│  Discovery      │ │  Management       │ │  (real-time)         │
└──┬──────────────┘ └──────────┬────────┘ └───────────────────────┘
   │                           │
┌──▼───────────────────────────▼──────────────────────────────────┐
│                      MATCHING ENGINE                              │
│                                                                  │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────────┐  │
│  │  Module 1 │   │  Module 2 │   │  Module 3 │   │  Module 4    │  │
│  │  Psych    │──▶│ Embedding │──▶│ Retrieval │──▶│ Reciprocal   │  │
│  │  Profile  │   │  Pipeline │   │  (Qdrant) │   │  Scorer      │  │
│  └──────────┘   └──────────┘   └──────────┘   └──────┬───────┘  │
│                                                       │          │
│  ┌───────────────────────────────────────────────────────┐      │
│  │  Module 5: Diversity Reranking (MMR + Bandits)         │      │
│  └──────────────────────────┬────────────────────────────┘      │
│                             │                                    │
│  ┌──────────────────────────▼────────────────────────────┐      │
│  │  Module 6: Feedback Loop (Online + Offline Learning)   │      │
│  └─────────────────────────────────────────────────────────┘      │
└──────────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────┐
│                      DATA LAYER                                   │
│  PostgreSQL (users, matches, outcomes)                            │
│  Redis (cache, bandit state, session)                             │
│  Qdrant (vector embeddings)                                       │
│  S3 (model artifacts, training data)                              │
└──────────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────────┐
│                    OBSERVABILITY                                   │
│  Prometheus + Grafana + MLflow + Sentry                           │
└──────────────────────────────────────────────────────────────────┘
```

## Request Flow (Matching)

```
1. User opens app → request next profile
2. API Gateway → Matching Engine → Module 3 (ANN recall)
3. Module 3: query Qdrant with user_embedding → 2000 candidates
4. Module 3: hard filter (age, location, dealbreakers) → 1500
5. Module 4: reciprocal score top 500 candidates
6. Module 5: MMR rerank → select top 1 (or top 10 for stack)
7. Module 5: add exploration bonus if Thompson Sampling fires
8. Return: { profile_id, score, reasons[3] }
9. Async: log impression, prepare next candidate
```

## Data Model (Core Entities)

```mermaid
erDiagram
    USER ||--o{ USER_PSYCHOLOGICAL_PROFILE : has
    USER ||--o{ USER_EMBEDDING : has
    USER ||--o{ SWIPE : makes
    USER ||--o{ MATCH : participates
    MATCH ||--o{ MESSAGE : contains
    MATCH ||--o{ DATE : may_lead_to
    DATE ||--o{ RELATIONSHIP : may_lead_to
    RELATIONSHIP ||--o{ SATISFACTION_SURVEY : evaluated_by
```

## Deployment Architecture

```
                    ┌─────────────────────────┐
                    │  Load Balancer (NLB)     │
                    └────────┬────────────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
        ┌─────▼────┐  ┌─────▼────┐  ┌─────▼────┐
        │ API      │  │ API      │  │ API      │
        │ Server 1 │  │ Server 2 │  │ Server N │
        └─────┬────┘  └─────┬────┘  └─────┬────┘
              │              │              │
              └──────────────┼──────────────┘
                             │
                    ┌────────▼────────┐
                    │  Qdrant Cluster │
                    │  (3 nodes, RF=2) │
                    └────────┬────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
        ┌─────▼────┐  ┌─────▼────┐  ┌─────▼────┐
        │ Postgres │  │  Redis   │  │  S3      │
        │ Primary  │  │ Cluster  │  │          │
        └──────────┘  └──────────┘  └──────────┘
```

## Performance Budget (P99)

| Stage | Budget |
|-------|--------|
| Embedding computation | 50ms |
| ANN search (Qdrant) | 20ms |
| Re-ranking (1000 candidates) | 100ms |
| Diversity reranking | 10ms |
| API overhead | 20ms |
| **Total** | **200ms** |

## Development Phases

| Phase | Modules | Duration | Deliverable |
|-------|---------|----------|-------------|
| P0 (MVP) | 1 (basic), 2 (text only), 3, 4 (basic), 6 (swipe feedback) | 3 months | Working matching with text profiles |
| P1 | 1 (full psych), 2 (images), 4 (conversation), 5 | 2 months | Multi-modal, diverse recommendations |
| P2 | 6 (outcomes), 7 (bias audit) | 1 month | Longitudinal learning, fairness |
| P3 | 2 (behavioral), 4 (long-term), 6 (bandit) | 2 months | Full system with RL exploration |
