# Prediction of H1N1 Vaccination

A logistic regression classifier that predicts whether a person received the H1N1 flu vaccine, built on a survey of 26,707 respondents. The project covers the full workflow: exploratory analysis, missing value treatment, encoding, modelling and choosing a decision threshold that suits the problem.

## Why the threshold matters

Only 21% of respondents were vaccinated, so a default 0.5 cut-off gives good accuracy but misses more than half of the people who actually took the vaccine. For a public health campaign, missing those people is the costly mistake, so the threshold was lowered using a decile (KS) analysis to favour recall.

## Results

Scores on the 25% held-out test set (6,677 respondents):

| Threshold | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Default (0.50) | 0.84 | 0.73 | 0.45 | 0.56 |
| KS-based (0.23) | 0.80 | 0.52 | **0.72** | **0.61** |

Lowering the threshold lifts recall on vaccinated respondents from 45% to 72% for a 4 point drop in accuracy. Training ROC AUC is 0.86.

## Architecture

![Prediction of H1N1 Vaccination architecture](docs/architecture.png)

## Approach

1. **Explore** each of the 32 predictors: worry and awareness about H1N1, protective behaviours, doctor recommendations, opinions on vaccine risk and effectiveness, and demographics.
2. **Treat missing values** column by column. Most are filled with the mode. Health insurance has 12,274 missing answers, too many to guess, so they become a separate "unknown" category.
3. **Encode** every predictor as categorical with one-hot encoding (69 features after dropping the first level).
4. **Check multicollinearity** with variance inflation factors.
5. **Train** a logistic regression on a 75/25 split.
6. **Evaluate** with confusion matrices, precision, recall, F1 and ROC AUC, then tune the threshold with a decile analysis.

## Tech stack

Python, pandas, NumPy, scikit-learn, statsmodels, Matplotlib, seaborn, Jupyter Notebook

## Running it

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib seaborn jupyter
jupyter notebook LogisticR_H1N1_Prediction.ipynb
```

The notebook loads the [dataset](https://raw.githubusercontent.com/Premalatha-success/Datasets/main/h1n1_vaccine_prediction.csv) directly from its URL, so no download is needed.

## Author

**Devendra Chaudhari** · [Portfolio](https://devachaudhari.github.io/Devendra-Portfolio/) · [LinkedIn](https://www.linkedin.com/in/devendra-chaudhari-40a79321a/)
