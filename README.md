# Credit Default Risk Modeling and AI-Assisted Validation

This repository combines two course projects from CEE 5930, Data Analytics and Big Data for Engineering Managers at Cornell University. The work analyzes credit card default risk using interpretable statistical modeling, borrower segmentation, and AI-assisted model validation.

## Project Overview

The analysis uses the ISLR `Default` dataset, which contains 10,000 credit card customers with default status, student status, credit card balance, and income. The project asks:

- Can borrower segments from K-means clustering improve credit default prediction?
- Which borrower attributes are most associated with default risk?
- Can an AI-assisted workflow reproduce a manual statistical baseline and responsibly extend it to a more complex model?

## Key Findings

- Credit card balance is the strongest and most stable predictor of default risk.
- K-means clustering creates useful borrower segments for communication and targeting, but cluster membership does not materially improve predictive performance beyond balance, income, and student status.
- Logistic regression achieved strong test discrimination, with AUC around 0.95.
- A Random Forest extension did not outperform the simpler model, suggesting that the dataset does not justify a more complex black-box model.
- AI tools can accelerate replication and code generation, but their outputs require human validation, especially when methodological tradeoffs are involved.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── README.md
├── docs/
│   ├── portfolio_summary.md
│   └── ai_validation_checklist.md
├── reports/
│   ├── project_1_credit_default_segmentation.docx
│   └── project_2_ai_augmented_credit_default_analysis.docx
└── src/
    └── credit_default_analysis.py
```

## Methods

The workflow has two parts.

Project 1 builds a manual analytical baseline:

- Standardize numeric variables for clustering.
- Use K-means to segment borrowers by balance and income.
- Train logistic regression models with and without cluster membership.
- Compare models using AUC, confusion matrix metrics, AIC, and interpretability.

Project 2 validates and extends the baseline:

- Use an AI assistant to reproduce the baseline workflow.
- Compare AI-generated results against the manual benchmark.
- Extend the analysis to Random Forest as a nonlinear model check.
- Audit where AI output was reliable and where it smoothed over methodological tradeoffs.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis:

```bash
python src/credit_default_analysis.py
```

By default, the script looks for `data/Default.csv`. If it is not present, it attempts to load the public ISLR dataset from an online source.

## Portfolio Notes

This project is intended to demonstrate:

- Applied machine learning for risk modeling
- Clear model comparison and validation
- Practical judgment about interpretability versus complexity
- Responsible use of AI in an analytical workflow
- Communication of technical results for managerial decision-making

The original reports are included in `reports/`. A shorter recruiter- and interviewer-friendly summary is available in `docs/portfolio_summary.md`.

## Attribution

The original course reports were completed by Group 18: Ruoxi Wang, Chi Zhang, Huiyu Zhu, and Junlin He. This repository packages the combined analytical story, reproducible code, and portfolio-facing documentation for Ruoxi Wang's professional profile.
