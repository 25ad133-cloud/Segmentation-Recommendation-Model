# Segmentation and Recommendation Model

A Python + Streamlit project for customer segmentation and product recommendations.

## Features
- RFM customer features: Recency, Frequency, and Monetary value.
- K-Means customer clustering using standardized RFM values.
- Human-readable segment labels.
- Popularity-based product recommendations excluding products already purchased by the selected customer.
- Streamlit dashboard with charts, customer details, recommendations, and CSV export.

## Project structure
```text
Segmentation-Recommendation-Model/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── transactions.csv
└── src/
    ├── __init__.py
    └── model.py
```

## Requirements
- Python 3.10 or newer
- pip

## Run on Windows PowerShell
Open PowerShell in the project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks environment activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run model analysis without dashboard
```powershell
python src/model.py
```
This writes `outputs/customer_segments.csv`.

## Dataset
`data/transactions.csv` is synthetic sample data for demonstration only. It does not represent real customers or actual transactions. Replace it only with data you are authorized to use.

Required columns:
- `customer_id`
- `purchase_date` (date format such as YYYY-MM-DD)
- `product_id`
- `product_name`
- `amount` (numeric transaction amount)

## Methodology
1. Calculate recency, frequency, and monetary value per customer.
2. Standardize RFM features.
3. Apply K-Means clustering (up to four clusters, depending on customer count).
4. Label clusters by average monetary value and frequency.
5. Recommend popular products the selected customer has not previously purchased.

## GitHub upload
Upload the complete project folder, including `src/` and `data/`. Do not upload `.venv/`.

```bash
git add .
git commit -m "Complete segmentation and recommendation project"
git push
```

After pushing, open the repository in a private/incognito browser window and verify that `app.py`, `README.md`, `requirements.txt`, `src/model.py`, `src/__init__.py`, and `data/transactions.csv` are visible.
