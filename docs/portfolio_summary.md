# Credit Default Risk Modeling and AI-Assisted Validation

## One-Sentence Summary

Built and validated a credit default risk workflow showing that a transparent logistic regression model outperformed a more complex Random Forest extension, while borrower clustering improved business interpretability rather than raw prediction.

## Problem

Credit default risk is a high-impact problem for lenders because missed payments create financial losses and can lead to inefficient credit allocation. The project uses 10,000 borrower records from the ISLR `Default` dataset to identify the variables most associated with default and evaluate whether segmentation or nonlinear machine learning improves prediction.

## Approach

The first project created the manual statistical baseline:

- Standardized balance and income for K-means clustering.
- Compared borrower segments using average balance, income, and default rate.
- Trained logistic regression models with and without cluster membership.
- Evaluated model quality using ROC/AUC, confusion matrix metrics, AIC, sensitivity, and specificity.

The second project used AI as an analytical assistant:

- Asked Gemini to reproduce the baseline workflow without seeing the original R code.
- Compared AI-generated results against the manual benchmark.
- Extended the workflow to Random Forest to test whether nonlinear patterns improved performance.
- Audited AI-generated code and explanations for correctness, reproducibility, and transparency.

## Results

- Balance was the dominant predictor of default risk.
- Income contributed little once balance was controlled.
- K-means produced interpretable borrower groups, including a low-balance low-risk segment and two higher-balance higher-risk segments.
- Cluster membership did not materially improve prediction over the baseline logistic regression model.
- Logistic regression achieved AUC around 0.95.
- Random Forest achieved lower AUC, around 0.87, suggesting added complexity was not justified for this dataset.

## Modeling Judgment

The main lesson is not that complex models are always unnecessary. The lesson is that model complexity needs to earn its place. In this dataset, the simpler model was easier to explain, performed better, and gave decision-makers a clearer risk signal.

The AI-assisted workflow was useful for speeding up replication and generating executable modeling code, but it also demonstrated the need for human review. In particular, AI output can present a clean recommendation without fully disclosing tradeoffs, such as the distinction between the mathematically best cluster count and the more interpretable business choice.

## Skills Demonstrated

- Logistic regression
- K-means clustering
- Random Forest model comparison
- ROC/AUC evaluation
- Class imbalance awareness
- AI-assisted analytics workflow design
- Model validation and reproducibility
- Translating analytical results into business recommendations
