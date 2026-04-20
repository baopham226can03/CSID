# Data Directory Structure

This directory should contain the datasets required for training and evaluating CSID.

## Required Data Files

Due to size and licensing constraints, the actual data files are **not included** in this source package. Please obtain them from the original sources.

### 1. News Articles

Location: `data/news_articles/`

Files needed:
```
politifact_train.pkl
politifact_test.pkl
gossipcop_train.pkl
gossipcop_test.pkl
lun_train.pkl
lun_test.pkl
```

**Format:** Python pickle files containing dictionaries with:
```python
{
    'news': [list of article texts (strings)],
    'labels': [list of binary labels (0=real, 1=fake)]
}
```

**Source:** 
- PolitiFact & GossipCop: https://github.com/KaiDMML/FakeNewsNet
- LUN Dataset: Contact original authors

### 2. Style Reframings

Location: `data/reframings/`

Files needed for each dataset (replace `{dataset}` with `politifact`, `gossipcop`, or `lun`):
```
{dataset}_train_objective.pkl
{dataset}_train_neutral.pkl
{dataset}_train_emotionally_triggering.pkl
{dataset}_train_sensational.pkl
```

**Format:** Python pickle files containing:
```python
{
    'rewritten': [list of style-transformed article texts]
}
```

**Generation:** These files contain LLM-generated style variants. You can regenerate them using GPT-4 or similar models with appropriate prompts for:
- **Reliable styles:** objective, neutral, journalistic tone
- **Unreliable styles:** emotionally triggering, sensational tone

### 3. Adversarial Test Sets

Location: `data/adversarial_test/`

Files needed:
```
politifact_test_adv_A.pkl
gossipcop_test_adv_A.pkl
lun_test_adv_A.pkl
```

**Format:** Same as news articles (dictionary with 'news' and 'labels')

**Purpose:** Test set articles rewritten in adversarial styles to evaluate robustness.

### 4. Veracity Attributions

Location: `data/veracity_attributions/`

Files needed for each dataset:
```
{dataset}_fake_standards_objective_emotionally_triggering.pkl
{dataset}_fake_standards_neutral_sensational.pkl
```

**Format:** Python pickle files containing:
```python
{
    'orig_fg': [content features for original articles],
    'mainstream_fg': [content features for reliable style variants],
    'tabloid_fg': [content features for unreliable style variants]
}
```

Each feature is a list/array representing binary indicators for content attributes such as:
- Lack of evidence
- Logical fallacies
- Unverified claims
- etc.

**Dimension:** Typically 4-8 binary features per article

## Data Preparation Steps

1. **Download datasets** from original sources
2. **Preprocess** to match the pickle format above
3. **Generate style variants** using LLM (GPT-4 recommended)
4. **Extract content attributes** using the method described in the paper
5. **Place files** in the appropriate subdirectories

## Example: Creating Pickle Files

```python
import pickle

# Example for news articles
data = {
    'news': [
        "Article text 1...",
        "Article text 2...",
    ],
    'labels': [0, 1]  # 0=real, 1=fake
}

with open('data/news_articles/politifact_train.pkl', 'wb') as f:
    pickle.dump(data, f)
```

## Data Statistics (Expected)

| Dataset    | Train | Test | Avg Length |
|------------|-------|------|------------|
| PolitiFact | 900   | 225  | ~500 tokens|
| GossipCop  | 6,336 | 1,584| ~300 tokens|
| LUN        | ~1,200| ~300 | ~400 tokens|

## Contact

For questions about data preparation or access:
- Nguyen Hong Vu: vunh@huit.edu.vn
- Pham Ngoc Bao: baopn@huit.edu.vn

## Citation

If using these datasets, please cite both this work and the original data sources.
