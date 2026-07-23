# AI-Assisted Analytics Validation Checklist

Use this checklist when AI tools support statistical modeling or data analysis.

## Reproducibility

- Fix random seeds for train/test splits and model training.
- Save package versions and modeling defaults.
- Keep prompts, assumptions, and generated code with the project record.
- Re-run important results from a clean session before reporting them.

## Baseline Validation

- Compare AI-generated results against a manual or previously trusted baseline.
- Check coefficient signs, magnitudes, and statistical significance.
- Confirm that model formulas match the intended analysis.
- Verify that train/test splits and preprocessing steps are consistent.

## Model Evaluation

- Use metrics that match the decision problem.
- For imbalanced classification, avoid relying only on accuracy.
- Compare AUC, sensitivity, specificity, precision, and F1 where relevant.
- Inspect whether a complex model improves performance enough to justify reduced interpretability.

## Methodological Transparency

- Ask the AI to show competing options, not just a final recommendation.
- Document tradeoffs between mathematical fit and business interpretability.
- Check unsupervised learning choices carefully because there may not be one objectively correct answer.
- Require plain-language explanations for decision-makers.

## Human Review

- Read generated code line by line before treating it as correct.
- Confirm that probability predictions, not hard class labels, are used for ROC/AUC.
- Look for default model settings that may need tuning.
- Treat AI output as a draft analytical assistant, not as the final authority.
