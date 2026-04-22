# Tree vs. Linear Disagreement Analysis

## Sample Details

- **Test-set index:** 777
- **True label:** 0
- **RF predicted P(churn=1):** 0.5998
- **LR predicted P(churn=1):** 0.1700
- **Probability difference:** 0.4299

## Feature Values

- **tenure:** 36.0
- **monthly_charges:** 20.0
- **total_charges:** 1077.33
- **num_support_calls:** 2.0
- **senior_citizen:** 0.0
- **has_partner:** 0.0
- **has_dependents:** 0.0
- **contract_months:** 1.0

## Structural Explanation

The tree model identifies a specific threshold or interaction (e.g., high support calls paired with low tenure) that triggers a sharp jump in churn risk. The linear model, constrained by additive coefficients, cannot capture this localized 'cliff' in probability.
