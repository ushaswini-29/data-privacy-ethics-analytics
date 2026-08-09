# Results Log — Data Privacy and Ethics in Large-Scale Analytics

## Baseline (No Privacy) — Logistic Regression, MinMax-scaled
| Metric | Value |
|---|---|
| Accuracy | 0.7078 |
| Precision | 0.6047 |
| Recall | 0.4815 |
| F1-score | 0.5361 |

## Differential Privacy (Laplace mechanism, averaged over 10 runs)
| Epsilon | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| 0.1 | 0.5422 | 0.3676 | 0.4093 | 0.3600 |
| 0.5 | 0.5890 | 0.4155 | 0.4148 | 0.4131 |
| 1.0 | 0.6052 | 0.4656 | 0.4019 | 0.4234 |
| 2.0 | 0.7019 | 0.5907 | 0.5130 | 0.5464 |
| 5.0 | 0.7227 | 0.6296 | 0.5167 | 0.5668 |
| 10.0 | 0.7162 | 0.6203 | 0.4944 | 0.5500 |

## Key Observations
- DP accuracy converges toward baseline as epsilon increases, confirming expected privacy-utility trade-off.
- Near-baseline accuracy achievable at epsilon ≈ 2.0, suggesting strong privacy protection possible with minimal utility cost on this dataset.
- Recall remains consistently lower under DP than baseline, warranting fairness/safety discussion in a healthcare context.

## K-Anonymity (joint quasi-identifier verification: Age, BMI, Pregnancies)
| k | Bins/column | Min group size | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|---|
| 2 | 3 | 2 | 0.7143 | 0.6136 | 0.5000 | 0.5510 |
| 5 | 2 | 32 | 0.7403 | 0.6667 | 0.5185 | 0.5833 |
| 10 | 2 | 32 | 0.7403 | 0.6667 | 0.5185 | 0.5833 |
| 20 | 2 | 32 | 0.7403 | 0.6667 | 0.5185 | 0.5833 |

## Key Observations (updated)
- Unlike DP, k-anonymity showed no accuracy degradation — accuracy slightly exceeded baseline at all tested k values, suggesting generalization of noisy quasi-identifiers can act as mild regularization.
- Generalization granularity saturates around k=5 for this dataset (only 3 quasi-identifiers, 768 records), so k=5/10/20 produce identical results — a limitation of dataset size/dimensionality worth noting.
- This contrasts sharply with DP, where low epsilon caused substantial accuracy loss — a key comparative finding: DP guarantees stronger, more granular privacy control at a tunable cost, while this k-anonymity

## PySpark Pipeline (Big Data / Scalability Demonstration)
| Metric | Value |
|---|---|
| Accuracy | 0.7886 |
| Weighted Precision | 0.7876 |
| Weighted Recall | 0.7886 |
| Weighted F1-score | 0.7794 |

Note: Implemented using Spark MLlib's Pipeline API (VectorAssembler, MinMaxScaler,
LogisticRegression) to demonstrate architectural compatibility with distributed,
large-scale data processing. Metrics use Spark's weighted averaging and an
unstratified split, and are therefore not directly numerically comparable to the
scikit-learn baseline — this pipeline's purpose is to validate scalability of the
preprocessing/training approach, not to outperform the baseline.