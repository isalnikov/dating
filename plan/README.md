# Matching Algorithm Implementation Plan

## Overview

This directory contains the detailed technical specifications for a state-of-the-art dating app matching algorithm targeting 98% compatibility prediction accuracy. The system uses a **hybrid multi-stage architecture** combining graph neural networks, reciprocal recommendation, and reinforcement learning.

## Modules

| # | Module | File | Purpose |
|---|--------|------|---------|
| 1 | Psychological Compatibility Model | `01-psychological-model.md` | Multi-dimensional user psychology profiling (attachment, values, Big 5, EQ) |
| 2 | User Embedding Pipeline | `02-embedding-pipeline.md` | Multi-modal encoder (text, image, psych, behavior) → unified 128d vector |
| 3 | Retrieval Engine | `03-retrieval-engine.md` | HNSW ANN search in Qdrant for candidate generation |
| 4 | Reciprocal Scorer | `04-reciprocal-scorer.md` | Two-sided compatibility scoring (attraction + conversation + long-term fit) |
| 5 | Diversity & Anti-Filter-Bubble | `05-diversity-anti-filter-bubble.md` | MMR reranking + Thompson Sampling exploration |
| 6 | Feedback Loop | `06-feedback-loop.md` | Online learning + A/B testing + longitudinal outcome tracking |
| 7 | Ethical Framework | `07-ethical-framework.md` | Bias audit, transparency, safety, privacy, inclusivity |

## Pipeline Flow

```
User Onboarding
    │
    ├──> Module 1: Psychological Profile
    │
    ├──> Module 2: Embedding Pipeline
    │
    ├──> Module 3: ANN Retrieval (1000 candidates)
    │
    ├──> Module 4: Reciprocal Scoring (100 candidates)
    │
    ├──> Module 5: Diversity Reranking (10 final)
    │
    └──> Module 6: Feedback → retrain Modules 1-4
         │
         └──> Module 7: Ethics audit throughout
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Framework | PyTorch, PyTorch Geometric |
| Embeddings | sentence-transformers, ViT |
| Vector DB | Qdrant (HNSW index) |
| Re-ranking | LightGBM + custom MLP |
| Bandit / RL | Thompson Sampling (NumPy) |
| Serving | FastAPI, ONNX Runtime |
| Orchestration | Airflow (retraining DAGs) |
| Monitoring | MLflow, Prometheus, Grafana |
| Data | PostgreSQL, Redis, S3 |

## Key Design Decisions

1. **Two-sided scoring** (Reciprocal Recommendation) — not just "who looks like you" but "who will mutually like each other"
2. **Multi-stage funnel** — recall→precision→diversity, each stage optimized for its objective
3. **Online + offline learning** — bandits for real-time adaptation, batch retraining for deep models
4. **Fairness baked in** — not bolted on after the fact
5. **Longitudinal outcomes** — the real metric is relationship duration, not swipe rate
