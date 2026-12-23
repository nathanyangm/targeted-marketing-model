# Targeted Marketing: Predicting Campaign Response

A machine learning project that predicts which customers will accept a marketing campaign, so that campaign spend goes to the customers most likely to respond. It covers the full model development life cycle: business problem, data preparation, modeling, evaluation, fairness, deployment, and monitoring.

**Main result:** on 412 held-out customers, contacting the model's top 40% reached 56 of 63 responders and earned a profit of 121. Contacting everyone lost 543.

**Where to find things**

- **Full write-up:** [final report](final_project/campaign_response_model_report.pdf)
- **Analysis:** [final notebook](final_project/campaign_response_model.ipynb)
- **Live app:** [CampaignIQ](https://target-marketing-project-0.streamlit.app/) turns a customer file into a ranked contact list ([how to use it](#10-running-the-application))

## 1. Business Problem

A mass campaign reaches everyone, so most of the money goes to customers who were never going to respond. In our dataset, only about 15% of customers accepted the latest campaign, and every contact costs money.

The data comes with a cost of 3 per contact and revenue of 11 per response. At those figures, a campaign breaks even only if more than about 27% of the people it contacts respond (3 ÷ 11). Contacting everyone therefore loses money.

Our goal is to score each customer's likelihood of responding, rank customers, and contact only the top of the list.

## 2. Data and Preparation

- **Source:** [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (Kaggle), 2,240 customers with demographics, household composition, spending by product category, purchase channels, and responses to five earlier campaigns and the latest one.
- **Target:** `Response` (1 = accepted the latest campaign).
- **Data quality:** we handled missing incomes, impossible birth years, a placeholder income of 666,666, rare marital labels, and 394 rows that share an identical record with another row.
- **Test set protection:** an 80/20 split, stratified on the response and group-aware so identical records never land on both sides. The test set (412 customers and 63 responders after removing exact copies) was not used to choose the model or its settings. Every value learned from data (medians, scaling, capping limits) comes from the training data only.
- **Features:** 27 predictors, including age, tenure, total spend, income per household member, and total earlier campaigns accepted. Skewed spending was log-transformed, numeric columns were standardized, and extreme values were capped at the 1st and 99th percentiles.

**The strongest pattern in the data:** customers who responded before respond again. The response rate rises from about 8% for customers with no earlier acceptances to about 79% for those who accepted three or more.

## 3. Modeling

We compared five models on the same 15 train/validation splits (5-fold cross-validation repeated 3 times), scored by PR-AUC, which measures how well the model ranks the rare responders above non-responders. The overfit gap is training PR-AUC minus validation PR-AUC, so smaller is better.

| Model | Validation PR-AUC | Overfit gap |
|---|---|---|
| **Logistic regression (chosen)** | 0.732 | 0.040 |
| Neural network (MLP) | 0.725 | 0.054 |
| Gradient boosting | 0.693 | 0.192 |
| Random forest | 0.650 | 0.317 |
| Stacking ensemble | 0.735 | 0.078 |

Gradient boosting and the random forest memorized much of the training data, which has only about 235 responders to learn from. The stacking ensemble scored highest, but its 0.003 edge is well within noise. We used the one-standard-error rule and chose the simplest model within it: a **logistic regression** (L2, C = 3). It is also easier to explain to a marketing team, because each prediction can be traced back to the predictors behind it.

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
| **Model's top 40%** | **165** | **56** | **+121** |

A random 40% still loses money, so the profit comes from the model's ranking and not only from contacting fewer people.

**What drives a response:** past campaign acceptances, catalog purchases, and meat spending push predictions up, and more days since the last purchase pushes them down. These are associations in the data, not proven causes.

**Fairness:** we checked who gets contacted across five attributes with the disparate impact ratio (the four-fifths rule, where a ratio below 0.80 fails). We then reweighed the training data on partner status, the attribute with the largest gap in training. Ratios below are measured on the validation and test customers combined.

| Attribute | Before | After reweighing | Result |
|---|---|---|---|
| Partner status | 0.60 | 0.85 | Passes |
| Age | 0.87 | 0.80 (0.796) | Just below |
| Education | 0.83 | 0.72 | Fails, but rests on a very small group (Basic education, about 2% of customers) |
| Children at home | 0.58 | 0.58 | Fails |
| Income | 0.55 | 0.54 | Fails |

Reweighing cost little accuracy (test PR-AUC went from 0.678 to 0.671), so we kept it. It fixed partner status but not the other gaps, and age and education got slightly worse.

## 5. What the Predictions Mean and How a Business Would Use Them

The model gives every customer a **score** between 0 and 1. A higher score means the customer looks more like the people who accepted the last campaign. The score is for ranking customers against each other. It is not an exact probability, because the model was trained with reweighing for fairness, so a score of 0.60 should not be read as "60% of these customers will respond."

On the test set, the ranking separates customers clearly:

| Group | Customers | Responders | Response rate |
|---|---|---|---|
| Top 40% (contact) | 165 | 56 | 33.9% |
| Bottom 60% (skip) | 247 | 7 | 2.8% |
| Everyone | 412 | 63 | 15.3% |

For the marketing objective, this means a company can skip more than half of its list and still reach almost 9 in 10 of the customers who would have responded.

**To make a campaign decision:**

1. **Score** the full customer list before the campaign.
2. **Rank** customers from highest to lowest score.
3. **Contact the top share of the list.** We used 40% as a rule set in advance. It favors reaching responders over the highest possible profit: on the test set, profit peaked at 243 with about 18% of customers contacted.
4. **Set the cutoff with real numbers.** Divide the cost of a contact by the revenue from a response to get the break-even response rate. Adding more customers pays off only while they respond above that rate.
5. **Keep a small random control group** (for example 5%) that is contacted regardless of score, so the company keeps learning about the responders the model would otherwise miss.

**Which cutoff fits which goal:**

| Goal | Cutoff | Trade-off |
|---|---|---|
| Highest profit from this campaign | Around 15% to 22% | Misses more responders |
| Reach most responders and still make a profit | 40% (our rule) | Lower profit |

These ranges come from one test set and the dataset's cost figures, so they are a starting point and not a fixed answer.

## 6. Recommendations

- **Run a pilot first.** Test the model on current customers, with a random control group, to confirm the lift and profit.
- **Use real costs.** Replace the dataset's cost and revenue figures with the company's own and set the contact cutoff by profit.
- **Record campaign history** (which offer, through which channel, and when). Past campaign behavior is the strongest signal, yet about 79% of customers have no earlier acceptances.
- **Set a fairness policy before the next campaign.** Decide with the business how much of the remaining gap in income, children at home, education, and age is acceptable.

## 7. Deployment and Monitoring

The model runs in **batch**: before each campaign the whole customer list is scored at once, because the top-40% rule needs every customer ranked against the others. Batches under 50 customers use a saved score cutoff instead.

`models/final_model_package/model.pkl` holds the fitted model, the preparation settings, the contact cutoffs, and the baselines used for monitoring. The code that prepares raw customer rows with those settings is in the final notebook and in `app/app.py`. The model is deployed as a [Streamlit app](https://target-marketing-project-0.streamlit.app/).

Monitoring checks:

| Check | Method | When | Alert |
|---|---|---|---|
| Data drift | Population Stability Index (PSI) for each predictor | Every batch | PSI above 0.25 |
| Score drift | PSI on the model's scores | Every batch | PSI above 0.25 |
| Fairness | Partner-status disparate impact | Every batch | Below 0.80 |
| Performance | PR-AUC and top-40% capture | After each campaign, once responses are in | Drop above 0.05 |

The model should be retrained when an alert is confirmed and at least once a year.

## 8. Repository Structure

```
├── app
│   ├── app.py                 <- Streamlit application
│   └── requirements.txt       <- Pinned packages for the app
├── data
│   └── raw                    <- Original dataset (marketing_campaign.csv)
├── final_project              <- Final notebook and written report
├── models
│   └── final_model_package    <- Saved model, model info, and requirements
├── weekly_assignments         <- Earlier weekly notebooks and reports from the course
├── .streamlit                 <- App theme settings
├── requirements.txt           <- Packages for the analysis
└── README.md
```

## 9. Reproducing the Analysis

**You need:** Git and Python 3.13 (the project was built with 3.13.11). The dataset is already in the repository, so there is nothing to download from Kaggle.

**Step 1. Get the code and create an environment**

```bash
git clone https://github.com/nathanyangm/targeted-marketing-model.git
cd targeted-marketing-model
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

**Step 2. Install the packages**

```bash
python -m pip install -r requirements.txt -r app/requirements.txt
```

This covers both the notebook and the app. Installing the two files together matters because `app/requirements.txt` pins the library versions the saved model was created with.

**Step 3. Run the notebook**

```bash
jupyter lab final_project/campaign_response_model.ipynb
```

Choose **Run > Run All Cells**. Keep the notebook in `final_project/`, because it finds the data by relative path. The model comparison step takes a few minutes.

**Step 4. Check the results**

The random seed is fixed, so section 9 of the notebook should show a test PR-AUC of 0.671, with 165 customers contacted, 56 responders reached, and a profit of 121.

Running the notebook also rewrites the files in `models/final_model_package/`. To go back to the committed version, run `git checkout -- models/final_model_package`.

## 10. Running the Application

The app (CampaignIQ) lets a marketing team use the model without writing code.

**Open the live app:** https://target-marketing-project-0.streamlit.app/

There is nothing to install. If the app has gone to sleep after a period without visitors, click the button on the page to wake it up and give it a minute to load.

### Using the app

**Step 1.** Upload a customer file. To try it out, download [`marketing_campaign.csv`](data/raw/marketing_campaign.csv) from this repository and upload it. For your own customers, click **Download blank template** and fill in the columns. Files can be comma or tab separated, and `Dt_Customer` must be in day-month-year format (for example `04-09-2012`).

**Step 2.** In the sidebar, set the share of customers to contact, the cost per contact, and the revenue per response.

**Step 3.** Read the results:

- **Campaign results:** customers to contact, responders reached, response rate, and profit, compared with contacting everyone and with a random group of the same size.
- **Profit curve:** how profit changes as more customers are contacted, and where it peaks.
- **Contact list:** each customer's rank, score, decision, and top reasons, with a button to download the list as a CSV.
- **Batch health check:** the drift, fairness, and performance checks from section 7. The **Simulate data drift** switch in the sidebar shows what an alert looks like.

**Two things to know when reading the numbers:**

- `marketing_campaign.csv` includes the customers the model was trained on, so the app's results on that file look better than they would on new customers. Section 4 has the held-out results.
- If the file has no `Response` column, responders and profit are estimates based on the model's scores. Use them to compare options, not as a forecast.

### Running the app locally

To run the app on your own computer, complete steps 1 and 2 of [section 9](#9-reproducing-the-analysis). Then, from the main project folder:

```bash
streamlit run app/app.py
```

It opens in the browser at `http://localhost:8501`. Press `Ctrl+C` in the terminal to stop it. The app uses the saved model, so the notebook does not need to be run first.

## 11. Limitations

- The data is a single snapshot of customers from one company (2012 to 2014), with one campaign as the target, so a different offer or season may change who responds.
- The test set has only 63 responders, so every test metric carries wide uncertainty.
- Cost and revenue figures come from the dataset and have not been checked against real business data.
- The model predicts who will respond, not who responds *because* they were contacted. Some of these customers might have bought anyway, and measuring that would need a group that is not contacted.
- Gaps by income, children at home, and education remain below the four-fifths rule, and age is just under it.

## Team

David Atobasire, Aryamani Boruah, Sky Lim, Nathan Yang. M.S. Applied Analytics, Boston College.
