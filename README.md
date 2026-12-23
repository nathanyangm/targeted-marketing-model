# Targeted Marketing: Predicting Campaign Response

A machine learning project that predicts which customers will accept a marketing campaign, so that campaign spend goes to the customers most likely to respond. It covers the full model development life cycle: business problem, data preparation, modeling, evaluation, fairness, deployment, and monitoring.

**Full write-up:** [final report](final_project/campaign_response_model_report.pdf)

## 1. Business Problem

A mass campaign reaches everyone, so most of the money goes to customers who were never going to respond. In our dataset, only about 15% of customers accepted the latest campaign, and every contact costs money. With the cost and revenue figures that come with the data (3 per contact, 11 per response), a campaign needs more than about 27% of the people it contacts to respond just to break even. Contacting everyone therefore loses money by design.

Our goal is to score each customer's likelihood of responding, rank customers, and contact only the top of the list.

## 2. Data and Preparation

- **Source:** [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (Kaggle), 2,240 customers with demographics, household composition, spending by product category, purchase channels, and responses to five earlier campaigns and the latest one.
- **Target:** `Response` (1 = accepted the latest campaign).
- **Data quality:** we handled missing incomes, impossible birth years, a placeholder income of 666,666, rare marital labels, and 394 rows that share an identical record with another row.
- **Test set protection:** an 80/20 split, stratified on the response and group-aware so identical records never land on both sides. The test set (412 customers, 63 responders) was untouched until the final evaluation, and every value learned from data (medians, scaling) comes from the training set only.
- **Features:** 27 predictors, including age, tenure, total spend, income per household member, and total earlier campaigns accepted. Skewed spending was log-transformed, numeric columns were standardized, and extreme values were capped at the 1st and 99th percentiles.

The strongest pattern in the data: customers who responded before respond again. The response rate rises from about 8% for customers with no earlier acceptances to about 79% for those who accepted three or more.

## 3. Modeling

We compared five models on the same 15 train/validation splits (5-fold cross-validation repeated 3 times), scored by PR-AUC, which measures how well the model ranks the rare responders above non-responders.

| Model | Validation PR-AUC | Overfit gap |
|---|---|---|
| Logistic regression | 0.732 | 0.040 |
| Neural network (MLP) | 0.725 | 0.054 |
| Gradient boosting | 0.693 | 0.192 |
| Random forest | 0.650 | 0.317 |
| Stacking ensemble | 0.735 | 0.078 |

The more complex models memorized the training data (only about 235 responders to learn from). The stacking ensemble scored highest, but its 0.003 edge is noise, so we used the one-standard-error rule and chose the simplest model within it: a **logistic regression** (L2, C = 3). Because it is linear, every coefficient has a plain reading.

## 4. Evaluation

On the held-out test set of 412 customers:

| Metric | Value |
|---|---|
| PR-AUC (random baseline ≈ 0.15) | 0.671 (95% bootstrap interval 0.561 to 0.774) |
| ROC-AUC | 0.890 |
| Responders captured in the top 40% of scores | 88.9% (56 of 63) |
| Response rate in the top 40% | 33.9% (break-even is about 27%) |

**What the model is worth** (cost 3 per contact, revenue 11 per response):

| Strategy (test set) | Customers contacted | Responders reached | Profit |
|---|---|---|---|
| Contact everyone | 412 | 63 | −543 |
| Random 40% | 165 | about 25 | −217 |
| Model's top 40% | 165 | 56 | +121 |

The gain comes from the model's ranking, not from contacting fewer people, since a random 40% still loses money.

**What drives a response:** past campaign acceptances, catalog purchases, and meat spending push predictions up, and more days since the last purchase pushes them down. These are associations in the data, not proven causes.

**Fairness:** we checked age, income, partner status, children at home, and education with the disparate impact ratio (the four-fifths rule, where a ratio below 0.80 fails). Reweighing on partner status raised its ratio from 0.60 to 0.85 at almost no cost to accuracy (PR-AUC 0.678 to 0.671). Income and children at home still fall short and age is borderline, so we report these gaps openly and recommend monitoring them.

## 5. What the Predictions Mean and How a Business Would Use Them

The model gives every customer a **score** that reflects how likely they are to respond. The score is for ranking, not an exact probability, because the model was trained with reweighing for fairness.

To make a campaign decision:

1. **Score** the full customer list before the campaign.
2. **Rank** customers from highest to lowest score.
3. **Contact the top share of the list.** We used 40% as a rule set in advance, which captured 88.9% of responders on the test set. Profit actually peaks earlier, at roughly 15% to 22% contacted, so the cutoff is a business dial. A company should set it using its real contact cost and revenue per response, since contacting more customers only pays off while the extra customers respond at more than about 27%.
4. **Keep a small random control group** (for example 5%) that is contacted regardless of score, so the model keeps learning about the responders it would otherwise miss.

## 6. Recommendations

- Run a pilot campaign on current customers, with a random control group, to confirm the lift and profit.
- Record campaign-level history (which offer, through which channel, and when). Past campaign behavior is the strongest signal, yet about 79% of customers have no earlier acceptances.
- Replace the dataset's cost and revenue figures with the company's real numbers and set the contact cutoff by profit.
- Decide with the business how much of the remaining fairness gap is acceptable, and set a fairness policy before the next campaign.

## 7. Deployment and Monitoring

The model runs in **batch**: before each campaign the whole customer list is scored at once, because the top-40% rule needs every customer ranked against the others. The saved model in `models/final_model_package` includes its preparation steps, so it accepts a raw customer file in the original format and returns each customer's probability, rank, and contact decision. Batches under 50 customers use a saved probability cutoff instead. The notebook's deployment section shows how to load and score with it.

Monitoring checks, run on every batch:

| Check | Method | Alert |
|---|---|---|
| Data drift | Population Stability Index (PSI) for each predictor | PSI above 0.25 |
| Score drift | PSI on the model's scores | PSI above 0.25 |
| Fairness | Partner-status disparate impact | Below 0.80 |
| Performance | PR-AUC and top-40% capture after each campaign | Drop above 0.05 |

The model should be retrained when an alert is confirmed and at least once a year.

## 8. Repository Structure

```
├── final_project              <- Final notebook and written report
├── weekly_assignments         <- Earlier weekly notebooks and reports from the course
├── data
│   └── raw                    <- Original dataset (marketing_campaign.csv)
├── models
│   └── final_model_package    <- Saved model, model info, and requirements
├── requirements.txt           <- Environment for reproducing the analysis
└── README.md
```

## 9. Reproducing the Analysis

```bash
git clone https://github.com/nathanyangm/targeted-marketing-model.git
cd targeted-marketing-model
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then open `final_project/campaign_response_model.ipynb` and run all cells from top to bottom. The dataset (`marketing_campaign.csv`) is included in `data/raw/`. The notebook follows the life-cycle stages above, from data preparation through monitoring.

The saved model was created with the library versions listed in `models/final_model_package/requirements.txt`, so use the same versions if you load it separately.

## 10. Limitations

- The data is a single snapshot of customers from one company (2012 to 2014), with one campaign as the target, so a different offer or season may change who responds.
- The test set has only 63 responders, so every test metric carries wide uncertainty.
- Cost and revenue figures come from the dataset and have not been checked against real business data.

## Team

David Atobasire, Aryamani Boruah, Sky Lim, Nathan Yang. M.S. Applied Analytics, Boston College.