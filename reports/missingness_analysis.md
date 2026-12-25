# EduPredict — Missingness Analysis

## Objective

Investigate missing values in the Day 30 prediction dataset and assess whether missingness is associated with future student withdrawal.

## Dataset

- Eligible student-course records: 27,356
- Non-withdrawn: 22,415
- Future withdrawals: 4,941

## Descriptive findings

| Feature | Non-withdrawn missing | Withdrawn missing |
|---|---:|---:|
| average_score | 27.81% | 30.10% |
| submission_rate | 19.87% | 10.65% |
| date_registration | 0.03% | 0.02% |

## Statistical association tests

Pearson's chi-square tests of independence were conducted between each feature's missingness indicator and the binary withdrawal outcome.

| Feature | Chi-square | df | P-value | Cramér's V |
|---|---:|---:|---:|---:|
| average_score | 10.4199 | 1 | 0.001247 | 0.0195 |
| submission_rate | 231.1933 | 1 | 3.274 × 10⁻⁵² | 0.0919 |
| date_registration | 0.0675 | 1 | 0.7951 | 0.0016 |

## Interpretation

- Average-score missingness has a statistically significant but very small association with withdrawal.
- Submission-rate missingness has a statistically significant, small association with withdrawal.
- Registration-date missingness is extremely rare. Its chi-square result should be interpreted cautiously because the minimum expected cell frequency is below five.

These findings describe associations and do not establish causal relationships or a formal missing-data mechanism.

## Proposed preprocessing strategy

1. Impute average_score using the training-set median.
2. Impute submission_rate using the training-set median.
3. Impute date_registration using the training-set median.
4. Add missingness indicators for these three variables.
5. Fit all preprocessing transformations using training data only.
6. Apply the fitted transformations to validation and test data without refitting.

## Limitations

The missingness tests are unadjusted comparisons. They do not account for course presentation, student characteristics, or other potential confounders. Missingness mechanisms cannot be conclusively classified using these tests alone.

## Conclusion

Missingness is potentially informative, particularly for assessment submission rate. Missingness indicators and training-only imputation will be evaluated as part of the predictive modeling pipeline.