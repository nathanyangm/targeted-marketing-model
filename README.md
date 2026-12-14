# Targeted Marketing: Predicting Campaign Response

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A machine learning project that predicts which customers will accept a marketing campaign, so that spend goes to the customers most likely to respond. Only about 15% of customers respond, and contacting everyone loses money.

## Results

The final model is a logistic regression with 27 predictors, adjusted to reduce bias on partner status. On a held-out test set of 412 customers:

| Metric | Value |
|---|---|
| PR-AUC (random baseline ≈ 0.15) | 0.671 |
| ROC-AUC | 0.890 |
| Responders captured in the top 40% of scores | 88.9% |

Contacting the model's top 40% earns a profit of **+121**, while contacting everyone loses **543**. The full analysis, including fairness and deployment, is in the [final report](final_project/campaign_response_model_report.pdf).

## Project Organization

```
├── final_project              <- Final notebook and written report
├── data
│   ├── raw                    <- Original dataset (marketing_campaign.csv)
│   └── processed              <- Cleaned data used for modeling
├── models
│   └── final_model_package    <- Saved model, model info, and requirements
├── targeted_marketing_model   <- Source code (features, training, prediction, plots)
├── archive                    <- Earlier weekly notebooks, reports, and models
├── pyproject.toml
└── requirements.txt
```

## Getting Started

```bash
git clone https://github.com/nathanyangm/targeted-marketing-model.git
cd targeted-marketing-model
pip install -r requirements.txt
```

Then open `final_project/campaign_response_model.ipynb` and run all cells from top to bottom.

## Data

[Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) from Kaggle. The target is `Response` (1 = accepted the most recent campaign).

## Team

David Atobasire, Aryamani Boruah, Sky Lim, Nathan Yang. M.S. Applied Analytics, Boston College.

Project structure based on [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).