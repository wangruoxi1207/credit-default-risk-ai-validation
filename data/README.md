# Data

This project uses the ISLR `Default` dataset.

Expected local file:

```text
data/Default.csv
```

The analysis script can also attempt to load the dataset from a public ISLR-compatible URL when the local CSV is unavailable. For the most reproducible run, place `Default.csv` in this directory before running:

```bash
python src/credit_default_analysis.py
```

Expected columns:

- `default`: whether the customer defaulted
- `student`: whether the customer is a student
- `balance`: credit card balance
- `income`: annual income
