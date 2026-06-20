# Module 7: Ethical Framework & Fairness

## Goal
Ensure the algorithm is fair, transparent, safe, and inclusive. Prevent amplification of societal biases and protect user privacy.

## 1. Bias Detection & Mitigation

### Audit Pipeline
Run continuously on every model version before deployment:

```python
class BiasAuditor:
    def __init__(self):
        self.protected_attributes = [
            'gender', 'age', 'race_ethnicity',
            'sexual_orientation', 'disability'
        ]

    def audit_model(self, model, test_data):
        results = {}
        for attr in self.protected_attributes:
            results[attr] = self.check_disparate_impact(model, test_data, attr)
            results[f"{attr}_demographic_parity"] = self.check_demographic_parity(
                model, test_data, attr
            )
        return results

    def check_disparate_impact(self, model, data, attr):
        """
        Disparate Impact Ratio = min(P(positive|group)) / max(P(positive|group))
        Target: >0.8 (80% rule, EEOC standard)
        """
        groups = data.groupby(attr)
        pos_rates = {g: model.predict_proba(d)['positive'].mean()
                     for g, d in groups}
        ratio = min(pos_rates.values()) / max(pos_rates.values())
        return {'disparate_impact_ratio': ratio, 'pass': ratio > 0.8}
```

### Fairness Constraints in Loss Function
For the Reciprocal Scorer, add a fairness regularization term:

```python
def fairness_regularized_loss(y_true, y_pred, sensitive_attr):
    base_loss = BCE(y_true, y_pred)

    # Demographic parity: equal exposure across groups
    group_means = aggregate_by_group(y_pred, sensitive_attr)
    parity_loss = variance(group_means)

    # Equal opportunity: equal TPR across groups
    tpr_by_group = compute_tpr_by_group(y_true, y_pred, sensitive_attr)
    equal_opp_loss = variance(tpr_by_group)

    return base_loss + 0.1 * parity_loss + 0.1 * equal_opp_loss
```

### Mitigation Strategies

| Bias Type | Detection | Mitigation |
|-----------|-----------|------------|
| Racial/gender preference amplification | Disparate impact ratio <0.8 | Fairness constraint in loss + reweight training data |
| Age discrimination | Correlation age→score >0.3 | De-bias embedding, age decorrelation layer |
| Body type bias | Image embedding correlation with swipe rate | Synthetic minority oversampling |
| Education/income bias | Demographic parity violation | Fairness constraint in diversity module (Module 5) |
| LGBTQ+ underrepresentation | Cluster analysis shows invisibility | Explicit inclusion in training data, balanced sampling |

## 2. Transparency & Explainability

### Why-This-Profile Feature
For each recommended profile, show 3 reasons:

```python
def explain_recommendation(user_a, user_b):
    reasons = []

    # Psychological compatibility
    psy_score = psychological_compatibility(user_a, user_b)
    if psy_score > 0.7:
        reasons.append("Your values and life goals align well")

    # Shared interests
    shared_hobbies = intersect(user_a.interests, user_b.interests)
    if len(shared_hobbies) >= 2:
        reasons.append(f"You both enjoy {shared_hobbies[0]} and {shared_hobbies[1]}")

    # Conversation starter
    prompt_overlap = match_prompts(user_a, user_b)
    if prompt_overlap:
        reasons.append(f"Reply to their prompt: '{prompt_overlap}'")

    # Behavioral match
    if user_a.right_swipe_rate < 0.3 and user_b.right_swipe_rate < 0.3:
        reasons.append("You're both selective — this could be special")

    return reasons[:3]
```

### Algorithmic Transparency Dashboard
User-facing page showing:
- "How matching works" — simplified explanation with examples
- Personal recommendation reasons (as above)
- Controls to adjust preference weights

## 3. Safety & Moderation

### Multi-Layer Moderation

```
Layer 1: Pre-filter (ML)
    ├── Image NSFW detection (CLIP-based)
    ├── Text toxicity (Detoxify / Perspective API)
    └── Fake account detection (behavioral anomalies)

Layer 2: Real-time (during chat)
    ├── Harassment detection
    ├── Scam pattern recognition
    └── Phone/contact sharing detection (flag for review)

Layer 3: Human Review
    ├── Reported content (target: <24h response)
    ├── Appeals
    └── Periodic audit of ML decisions
```

### Safety Features
- **Photo verification:** Liveness check + similarity to uploaded photos
- **Block & report:** One-tap with category selection
- **Emergency break:** Users can pause their account instantly
- **Date check-in:** Optional: share ETA/location with trusted contact

## 4. Data Privacy & GDPR Compliance

### Data Minimization
```yaml
data_retention:
  swipe_history: 90 days (then anonymized)
  messages: 12 months (then deleted)
  psychological_profile: until account deletion
  location_history: 7 days
  embedding_vectors: 30 days after last activity

processing_consent:
  psychological_analysis: opt-in (default off)
  behavioral_profiling for matching: required for service
  data_for_research: separate opt-in
```

### Privacy-Preserving Techniques
- **Differential privacy:** Add Laplace noise to embeddings (ε=2.0)
- **Federated learning:** User behavioral model trains on-device, only gradient updates sent
- **Encrypted embeddings:** Embeddings stored AES-256 encrypted, decrypted only at inference time in isolated enclaves
- **Data portability:** Full export in JSON format within 30 days (GDPR Art. 20)

## 5. Inclusivity

### Design Principles
1. **Gender options:** Free-text + pronoun fields, not binary
2. **Orientation:** All orientations visible, no "default" filtering
3. **Disability:** Accessibility-first design, screen-reader friendly
4. **Age range:** No default ranges, let user set explicitly
5. **Relationship goals:** "Not sure yet" = valid option, not second-class

### Algorithmic Inclusion
```sql
-- Ensure diverse representation in training:
-- Stratified sampling by:
--   gender_identity (min 5% per group)
--   age bucket (18-25, 26-35, 36-45, 46+)
--   ethnicity (as self-reported)
--   sexual_orientation

-- Re-weight training samples to correct for platform demographic skew:
UPDATE training_data
SET weight = population_proportion / platform_proportion
WHERE demographic_group = $1;
```

## 6. Measurement & Accountability

### Ethical Metrics Dashboard
```promql
# Disparate impact (rolling 7d)
min(positive_rate by (gender)) / max(positive_rate by (gender))

# Reporting equity
report_rate by (race)  # target: within 0.5x-2x of population rate

# Block rate fairness
block_rate by (gender, age)  # target: no demographic >2x mean

# Explanatory coverage
percentage_of_recommendations_with_explanation  # target: >95%
```

### External Audit
- Annual third-party fairness audit
- Published transparency report (biannual)
- User research panel for under-represented groups
- Bug bounty for bias/ethics issues

## Implementation Priority

| Phase | Features | Timeline |
|-------|----------|----------|
| P0 (Launch) | NSFW filter, text toxicity, photo verification, block/report, basic explainability | MVP |
| P1 (3mo) | Fairness audit pipeline, demographic parity constraint, differential privacy | Post-MVP |
| P2 (6mo) | Federated learning, expanded inclusivity features, external audit program | v2 |
| P3 (12mo) | Transparency dashboard, research publication of fairness methodology | v3 |
