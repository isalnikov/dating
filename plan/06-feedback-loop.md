# Module 6: Feedback Loop & Continuous Learning

## Goal
Close the loop between algorithm predictions and real-world outcomes. Continuously improve the model by learning from implicit signals, explicit feedback, and longitudinal relationship data.

## Architecture

```
User Interaction
    │
    ├── Immediate (real-time) ──→ Online Learning Pipeline
    │   ├── Swipe left/right
    │   ├── Match
    │   └── Message sent
    │
    ├── Short-term (hourly) ──→ Feature Update Pipeline
    │   ├── Conversation quality
    │   ├── Response time
    │   └── Date planning (calendar intent)
    │
    └── Long-term (weekly+) ──→ Model Retraining Pipeline
        ├── Relationship status
        ├── Relationship duration
        └── Satisfaction surveys
```

## 1. Online Learning (Real-Time)

### Streaming Update
Each user interaction updates a lightweight model incrementally:

```python
class OnlineLearner:
    def __init__(self):
        self.user_factors = RedisDict()  # user_id → factor_vector
        self.lr = 0.01

    def on_swipe(self, user_id, candidate_id, action):
        # action: 'right' = 1, 'left' = 0
        u_emb = self.user_factors[user_id]
        c_emb = self.user_factors[candidate_id]

        # simple logistic regression update
        pred = sigmoid(dot(u_emb, c_emb))
        error = action - pred

        # update both user and candidate factors
        self.user_factors[user_id] += self.lr * error * c_emb
        self.user_factors[candidate_id] += self.lr * error * u_emb
```

### Contextual Bandit Update
```python
def update_bandit(user_id, candidate_id, cluster_id, reward):
    # Beta distribution update
    alpha_key = f"bandit:{user_id}:{cluster_id}:alpha"
    beta_key = f"bandit:{user_id}:{cluster_id}:beta"

    if reward > 0:  # right swipe or match
        redis.incr(alpha_key)
    else:
        redis.incr(beta_key)
```

## 2. Short-Term Feedback (Hourly Batch)

### Behavioral Feature Refresh
```sql
-- Hourly: update behavioral embedding features
INSERT INTO user_behavioral_features (user_id, feature, value, updated_at)
VALUES
    ($1, 'swipe_right_rate', $2, NOW()),
    ($1, 'avg_view_time_sec', $3, NOW()),
    ($1, 'match_rate', $4, NOW()),
    ($1, 'conversation_initiation_rate', $5, NOW()),
    ($1, 'avg_message_length', $6, NOW())
ON CONFLICT (user_id, feature) DO UPDATE
SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at;
```

### Signal Quality Scoring
```python
def score_conversation_quality(messages):
    if len(messages) < 4:
        return None  # too short to score

    features = {
        'exchange_count': min(len(messages) // 2, 20),
        'avg_response_time_min': median(response_times(messages)),
        'question_ratio': count_questions(messages) / len(messages),
        'emoji_usage': count_emojis(messages) / total_chars(messages),
        'message_length_balance': min_ratio(avg_len_user1, avg_len_user2),
        'date_proposal_signals': contains_date_keywords(messages),
    }
    return features
```

## 3. Long-Term Outcomes (Offline Retraining)

### Outcome Tracking
```sql
CREATE TABLE user_outcomes (
    user_id UUID,
    pair_id UUID,
    matched_at TIMESTAMP,
    first_date_at TIMESTAMP,
    relationship_started_at TIMESTAMP,
    relationship_ended_at TIMESTAMP,
    relationship_duration_days INT,
    satisfaction_score INT,       -- 1-10, from survey
    post_breakup_feedback TEXT,   -- optional
    PRIMARY KEY (user_id, pair_id)
);
```

### Model Retraining Schedule

| Model | Retrain Frequency | Data Window | Trigger |
|-------|------------------|-------------|---------|
| User Embeddings | Daily | 7 days rolling | Scheduled |
| Reciprocal Scorer | Weekly | 90 days | Monday 03:00 |
| Psychological weights | Monthly | 180 days | 1st of month |
| Diversity MMR lambda | Bi-weekly | 30 days | A/B test result |
| Bandit priors | Continuous | No window | Per interaction |

### Retraining Pipeline (Airflow DAG)

```
DAG: model_retraining

t1 = TriggerDagRunOperator(task_id='collect_training_data')
t2 = FeatureEngineeringOperator(task_id='build_features')
t3 = TrainScorerOperator(task_id='train_reciprocal_scorer')
t4 = EvaluateOperator(task_id='eval_on_holdout')
t5 = PromoteOperator(task_id='promote_if_improved')

t1 >> t2 >> t3 >> t4 >> t5

# Guard: only promote if NDCG@10 improves >1% on holdout
```

## 4. A/B Testing Framework

### Experiment Design
```python
@dataclass
class Experiment:
    name: str
    control_model: str  # e.g., "reciprocal_v2.1"
    treatment_model: str
    metrics: List[str]
    traffic_split: float = 0.1  # 10% of users
    min_duration_days: int = 14
    min_pairs: int = 1000

    # Success metrics
    primary_metric: str = "date_rate"  # matches → first date
    guardrail_metrics: List[str] = field(
        default_factory=lambda: [
            "user_churn_rate",  # must not increase
            "match_rate",       # must not decrease by >5%
            "report_rate",      # safety metric
        ]
    )
```

### Metrics Warehouse
```sql
CREATE TABLE ab_test_results (
    experiment_id TEXT,
    variant TEXT,
    user_count INT,
    match_rate FLOAT,
    conversation_rate FLOAT,       # matches with >5 messages
    date_rate FLOAT,                # matches → in-person date
    relationship_rate FLOAT,        # matches → 3+ month relationship
    avg_message_count FLOAT,
    time_to_first_date_hrs FLOAT,
    user_retention_day7 FLOAT,
    user_retention_day30 FLOAT,
    report_rate FLOAT,
    p_value FLOAT,
    is_winner BOOLEAN,
    deployed_at TIMESTAMP
);
```

## 5. Concept Drift Detection

Monitor for distribution shifts that invalidate the current model:

```python
def detect_concept_drift():
    # Compare last 7 days vs same period 4 weeks ago
    metrics = {
        'avg_swipe_right_rate': compare_daily('swipe_right_rate', 7, 28),
        'avg_match_rate': compare_daily('match_rate', 7, 28),
        'avg_conversation_length': compare_daily('avg_messages', 7, 28),
        'embedding_cluster_distribution': js_divergence(
            recent_clusters, reference_clusters
        ),
    }

    alerts = []
    for metric, (current, baseline, divergence) in metrics.items():
        if divergence > 2.0:  # 2 standard deviations
            alerts.append(f"Concept drift detected in {metric}")

    return alerts
```

## Success Metrics (North Star)

| Tier | Metric | Target | Source |
|------|--------|--------|--------|
| Primary | Successful dates per user/month | >1 | Internal tracking |
| Primary | Relationship formation rate (>3mo) | >15% of matches | Longitudinal survey |
| Secondary | User retention D30 | >40% | Product analytics |
| Secondary | Average relationship satisfaction | >7.5/10 | Survey |
| Guardrail | Abuse reports | <0.1% of interactions | Moderation pipeline |
| Guardrail | User churn due to algorithm | <5% | Exit survey |
