# Algorithm comparison

Generated 2026-12-15 by `python -m scripts.compare_algorithms`.

## Protocol

Same data, features, locked stratified 80/20 split (seed 42), blank handling and Platt calibration for every algorithm; real data only, no oversampling or class re-weighting. Hyperparameters tuned on the 80% train split only (grid search, 5-fold CV, AUC). The 85%-recall screening cut-off is chosen on the train split's out-of-fold predictions and applied unchanged to the held-out 20% test split, which is scored once. Confidence intervals: 1,000 bootstrap resamples of the test split (same resamples for every algorithm, so differences are paired).

## Diabetes

| Algorithm | CV AUC | Test AUC (95% CI) | Δ AUC vs XGBoost (95% CI) | Brier (no-skill) | 85%-recall cut-off | Test recall (95% CI) | Test specificity | Flagged |
|---|---|---|---|---|---|---|---|---|
| LightGBM | 0.879 | 0.875 (0.852–0.898) | 0.015 (0.004–0.026) | 0.086 (0.131) | 12.9% | 0.845 (0.800–0.892) | 73.5% | 35.4% |
| Random Forest | 0.875 | 0.869 (0.845–0.892) | 0.008 (-0.003–0.020) | 0.087 (0.131) | 13.8% | 0.849 (0.804–0.893) | 72.6% | 36.3% |
| MLP (neural network) | 0.872 | 0.868 (0.844–0.891) | 0.007 (-0.006–0.022) | 0.089 (0.131) | 12.2% | 0.837 (0.794–0.884) | 71.9% | 36.7% |
| Logistic Regression | 0.871 | 0.862 (0.838–0.885) | 0.001 (-0.012–0.015) | 0.089 (0.131) | 12.3% | 0.808 (0.762–0.858) | 74.1% | 34.4% |
| XGBoost (shipped) | 0.864 | 0.861 (0.836–0.884) | — | 0.089 (0.131) | 11.7% | 0.833 (0.786–0.881) | 71.4% | 37.0% |
| KNN | 0.856 | 0.850 (0.823–0.874) | -0.011 (-0.024–0.005) | 0.094 (0.131) | 13.1% | 0.853 (0.807–0.897) | 68.9% | 39.5% |
| SVM (RBF) | 0.844 | 0.827 (0.799–0.856) | -0.033 (-0.054–-0.011) | 0.090 (0.131) | 12.9% | 0.804 (0.754–0.852) | 61.8% | 44.7% |
| Gaussian Naive Bayes | 0.747 | 0.748 (0.710–0.786) | -0.113 (-0.145–-0.079) | 0.103 (0.131) | 5.4% | 0.829 (0.781–0.873) | 25.9% | 75.5% |

## CKD

| Algorithm | CV AUC | Test AUC (95% CI) | Δ AUC vs XGBoost (95% CI) | Brier (no-skill) | 85%-recall cut-off | Test recall (95% CI) | Test specificity | Flagged |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.795 | 0.807 (0.772–0.841) | 0.001 (-0.013–0.015) | 0.114 (0.153) | 9.7% | 0.887 (0.840–0.931) | 48.1% | 58.8% |
| XGBoost (shipped) | 0.801 | 0.806 (0.770–0.839) | — | 0.115 (0.153) | 9.7% | 0.887 (0.841–0.931) | 48.9% | 58.2% |
| LightGBM | 0.803 | 0.805 (0.770–0.839) | -0.001 (-0.012–0.012) | 0.115 (0.153) | 10.3% | 0.856 (0.805–0.903) | 50.8% | 56.1% |
| Random Forest | 0.803 | 0.803 (0.768–0.837) | -0.003 (-0.014–0.009) | 0.117 (0.153) | 9.6% | 0.866 (0.817–0.915) | 51.0% | 56.1% |
| Gaussian Naive Bayes | 0.778 | 0.799 (0.767–0.831) | -0.007 (-0.024–0.013) | 0.121 (0.153) | 11.2% | 0.881 (0.837–0.926) | 50.4% | 56.8% |
| MLP (neural network) | 0.785 | 0.797 (0.759–0.833) | -0.009 (-0.022–0.006) | 0.115 (0.153) | 10.4% | 0.835 (0.782–0.888) | 56.4% | 51.1% |
| SVM (RBF) | 0.786 | 0.793 (0.758–0.830) | -0.012 (-0.035–0.011) | 0.117 (0.153) | 9.6% | 0.902 (0.860–0.942) | 40.5% | 65.3% |
| KNN | 0.789 | 0.781 (0.746–0.817) | -0.024 (-0.041–-0.007) | 0.123 (0.153) | 10.7% | 0.840 (0.789–0.891) | 50.7% | 55.9% |

## Heart disease (10-year)

| Algorithm | CV AUC | Test AUC (95% CI) | Δ AUC vs XGBoost (95% CI) | Brier (no-skill) | 85%-recall cut-off | Test recall (95% CI) | Test specificity | Flagged |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.736 | 0.701 (0.651–0.748) | 0.007 (-0.008–0.022) | 0.122 (0.129) | 9.5% | 0.845 (0.777–0.906) | 47.3% | 57.5% |
| XGBoost (shipped) | 0.733 | 0.695 (0.644–0.744) | — | 0.121 (0.129) | 10.3% | 0.814 (0.743–0.881) | 47.6% | 56.8% |
| MLP (neural network) | 0.684 | 0.693 (0.642–0.739) | -0.002 (-0.022–0.017) | 0.121 (0.129) | 10.8% | 0.798 (0.722–0.861) | 49.8% | 54.7% |
| KNN | 0.727 | 0.685 (0.635–0.732) | -0.010 (-0.032–0.014) | 0.122 (0.129) | 10.1% | 0.814 (0.740–0.881) | 45.9% | 58.3% |
| Random Forest | 0.730 | 0.682 (0.630–0.730) | -0.013 (-0.029–0.004) | 0.122 (0.129) | 10.6% | 0.806 (0.732–0.878) | 48.0% | 56.4% |
| LightGBM | 0.725 | 0.673 (0.621–0.721) | -0.022 (-0.036–-0.008) | 0.123 (0.129) | 10.2% | 0.767 (0.689–0.839) | 47.3% | 56.4% |
| Gaussian Naive Bayes | 0.713 | 0.664 (0.614–0.714) | -0.031 (-0.062–0.001) | 0.128 (0.129) | 11.0% | 0.775 (0.696–0.847) | 45.3% | 58.1% |
| SVM (RBF) | 0.658 | 0.537 (0.473–0.601) | -0.157 (-0.218–-0.096) | 0.130 (0.129) | 11.9% | 0.744 (0.664–0.823) | 20.2% | 79.0% |

## High blood pressure

| Algorithm | CV AUC | Test AUC (95% CI) | Δ AUC vs XGBoost (95% CI) | Brier (no-skill) | 85%-recall cut-off | Test recall (95% CI) | Test specificity | Flagged |
|---|---|---|---|---|---|---|---|---|
| MLP (neural network) | 0.814 | 0.813 (0.790–0.833) | 0.012 (0.002–0.021) | 0.169 (0.231) | 28.2% | 0.876 (0.849–0.904) | 59.5% | 57.6% |
| Logistic Regression | 0.809 | 0.809 (0.786–0.831) | 0.009 (0.002–0.016) | 0.169 (0.231) | 27.0% | 0.848 (0.817–0.880) | 61.8% | 55.1% |
| Random Forest | 0.812 | 0.805 (0.783–0.826) | 0.004 (-0.000–0.010) | 0.170 (0.231) | 29.5% | 0.838 (0.806–0.867) | 62.1% | 54.5% |
| SVM (RBF) | 0.808 | 0.805 (0.782–0.827) | 0.004 (-0.005–0.013) | 0.172 (0.231) | 22.7% | 0.843 (0.812–0.872) | 61.9% | 54.9% |
| LightGBM | 0.815 | 0.804 (0.782–0.826) | 0.004 (-0.002–0.010) | 0.171 (0.231) | 28.3% | 0.853 (0.824–0.883) | 61.2% | 55.7% |
| KNN | 0.806 | 0.804 (0.781–0.826) | 0.003 (-0.007–0.012) | 0.171 (0.231) | 28.5% | 0.860 (0.828–0.888) | 60.7% | 56.3% |
| XGBoost (shipped) | 0.810 | 0.801 (0.778–0.821) | — | 0.173 (0.231) | 28.3% | 0.860 (0.828–0.887) | 61.1% | 56.0% |
| Gaussian Naive Bayes | 0.789 | 0.786 (0.762–0.808) | -0.014 (-0.026–-0.003) | 0.186 (0.231) | 26.5% | 0.846 (0.817–0.875) | 59.9% | 56.3% |

## What each algorithm can do inside this app

| Algorithm | Handles blanks itself | Can force risk factors to only raise risk | Exact, fast SHAP |
|---|---|---|---|
| XGBoost (shipped) | yes | yes | yes |
| LightGBM | yes | yes (not used here) | yes |
| Random Forest | yes | no | yes |
| Logistic Regression | no | no | no (coefficients are directly interpretable) |
| SVM (RBF) | no | no | no |
| KNN | no | no | no |
| Gaussian Naive Bayes | no | no | no |
| MLP (neural network) | no | no | no |

## Reading this

Differences are judged by the paired bootstrap interval of the AUC difference against XGBoost: if the interval includes 0, the data do not show a clear difference.

- **Diabetes**: clearly better than XGBoost: LightGBM; no clear difference from XGBoost: Logistic Regression, Random Forest, KNN, MLP (neural network); clearly worse than XGBoost: SVM (RBF), Gaussian Naive Bayes.
- **CKD**: no clear difference from XGBoost: Logistic Regression, SVM (RBF), Random Forest, LightGBM, Gaussian Naive Bayes, MLP (neural network); clearly worse than XGBoost: KNN.
- **Heart disease (10-year)**: no clear difference from XGBoost: Logistic Regression, Random Forest, KNN, Gaussian Naive Bayes, MLP (neural network); clearly worse than XGBoost: SVM (RBF), LightGBM.
- **High blood pressure**: clearly better than XGBoost: Logistic Regression, MLP (neural network); no clear difference from XGBoost: SVM (RBF), Random Forest, LightGBM, KNN; clearly worse than XGBoost: Gaussian Naive Bayes.

The earlier `reports/paper/diabetes_thresholds.csv` chose its thresholds on the test split; the screening cut-offs here are chosen on the training split only and replace that approach.
