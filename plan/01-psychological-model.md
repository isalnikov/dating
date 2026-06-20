# Module 1: Psychological Compatibility Model

## Goal
Build a scientifically grounded user psychology profile that predicts long-term relationship compatibility beyond surface-level interests.

## Inputs
- Onboarding questionnaire (gamified, 10-15 min)
- Behavioral signals from profile interactions
- Optional: periodic check-in surveys

## Psychological Dimensions

### 1. Attachment Style (Bartholomew & Horowitz, 1991)
- **Secure** — comfortable with intimacy and autonomy
- **Anxious-Preoccupied** — craving closeness, fear of abandonment
- **Dismissive-Avoidant** — self-sufficient, uncomfortable with closeness
- **Fearful-Avoidant** — desire closeness but fear getting hurt

**Detection method:** 12-item ECR-RS (Experience in Close Relationships – Relationship Structures) embedded into a "friendship quiz" scenario.

### 2. Core Values (Schwartz Value Theory)
10 universal value types mapped:
- Self-Direction, Stimulation, Hedonism, Achievement, Power, Security, Conformity, Tradition, Benevolence, Universalism

**Detection method:** Best-worst scaling game — "Which matters more to you?" paired comparisons.

### 3. Big Five Personality (IPIP-NEO-120)
- Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism

**Detection method:** Short-form 20-item questionnaire with peer-comparison anchoring ("Compared to most people, I...").

### 4. Emotional Intelligence
- Self-awareness, empathy, emotion regulation, social skills

**Detection method:** Scenario-based choices ("Your partner forgot your plans. How do you react?").

### 5. Life Goals Alignment
- Family/career/social/lifestyle trajectory over 1/5/20 year horizons

**Detection method:** Timeline drag-and-drop game — arrange life milestones in order of priority.

## Psychological Fingerprint Vector
All dimensions encoded into a **192-dimensional float vector**:

| Block | Dimensions | Source |
|-------|-----------|--------|
| Attachment style (4 categories, soft) | 4 | ECR-RS |
| Core values (10 values, normalized) | 10 | Best-worst scaling |
| Big Five (5 traits) | 5 | IPIP-20 |
| Facets (6 per trait) | 30 | IPIP extension |
| Emotional intelligence | 8 | Scenario responses |
| Life goals vector | 20 | Timeline game |
| Relationship history patterns | 15 | Past relationship data |
| Communication style | 12 | Chat analysis (post-match) |
| **Psychological embedding** (learned) | **88** | MLP compressed from all above |

## Compatibility Formula

### Homophily Principle (weight: 0.5)
Similarity in values, personality, life goals predicts stability (Byrne, 1971; Luo & Klohnen, 2005):

```
value_sim = cosine_similarity(v1, v2)
personality_sim = 1 - normalized_euclidean(big5_1, big5_2)
```

### Complementarity Principle (weight: 0.2)
Certain traits complementary (e.g., one partner high conscientiousness, the other moderate):

```
attachment_score = 1 - |anxiety_1 * avoidance_2 - anxiety_2 * avoidance_1|
```

### Secure Base Score (weight: 0.2)
Pairs where both bring secure attachment + emotional maturity have ~3x lower breakup rate:

### Dynamic Potential (weight: 0.1)
Growth mindset, conflict resolution skill, similarity in rate of personal growth.

## Final Compatibility Score

```
compatibility(A, B) = 0.50 * homophily(A, B)
                     + 0.20 * complementarity(A, B)
                     + 0.20 * secure_base(A, B)
                     + 0.10 * dynamic_potential(A, B)
```

Weights are learnable via Bayesian optimization over longitudinal outcome data.

## Data Schema

```sql
CREATE TABLE user_psychological_profile (
    user_id UUID PRIMARY KEY,
    attachment_secure FLOAT,
    attachment_anxious FLOAT,
    attachment_avoidant FLOAT,
    attachment_fearful FLOAT,
    value_self_direction FLOAT,
    value_stimulation FLOAT,
    value_hedonism FLOAT,
    value_achievement FLOAT,
    value_power FLOAT,
    value_security FLOAT,
    value_conformity FLOAT,
    value_tradition FLOAT,
    value_benevolence FLOAT,
    value_universalism FLOAT,
    big5_openness FLOAT,
    big5_conscientiousness FLOAT,
    big5_extraversion FLOAT,
    big5_agreeableness FLOAT,
    big5_neuroticism FLOAT,
    eq_self_awareness FLOAT,
    eq_empathy FLOAT,
    eq_regulation FLOAT,
    eq_social_skills FLOAT,
    life_goals_vector FLOAT[20],
    communication_style FLOAT[12],
    psychological_embedding FLOAT[88],
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);
```

## Boundaries
- **Does NOT** predict attraction/spark — that's Module 4 (Reciprocal Scorer)
- **Does NOT** filter candidates — only scores existing candidates from recall phase
- **Cold start:** Default to population-average profile, refine with each completed game/question
