# Supply Chain Analytics and Late Delivery Risk Prediction

A leakage-aware machine learning project that predicts whether an order is at risk of late delivery, using only information available when the order is placed. The trained model is served through a Flask web app.

**Live demo:** [https://fabil.pythonanywhere.com/](https://fabil.pythonanywhere.com/)

**Jira board:** [DCSC project](https://praveenbaby456-1794893027202.atlassian.net/jira/software/projects/DCSC/list)

---

## Authors

- **Fabil Faisal PT**
- **Praveen Baby**
- **Abhay Krishna**

ICTAK Data Science & Analytics Program

---

## Problem Statement

Late deliveries raise costs and reduce customer trust. This project asks: **can we flag an order's late-delivery risk at the moment it is placed?**

Fields recorded after shipping would make the task trivial, so they are removed. The model learns only from order-time information.

## Objectives

- Build a leakage-aware dataset by removing fields known only after shipping.
- Compare eight classifiers on the same 80/20 train-test split.
- Select the best model and prune low-signal features.
- Deploy the model as a Flask web app that returns a risk label and probability.

## Dataset

- **Source:** DataCo Smart Supply Chain dataset (Mendeley Data)
- **Size:** 180,519 rows, 53 columns
- **Target:** `Late_delivery_risk` (1 = late risk, 0 = no risk); about 54.8% of orders are labelled 1
- **Missing data:** `Product Description` is entirely empty and `Order Zipcode` is about 86% empty, so both are dropped

To retrain the model, place the CSV at `Data/DataCoSupplyChainDataset.csv`. It is not needed to run the web app.

## Methodology

1. **Inspect and explore** the data: types, missing values, distributions, correlations, outliers.
2. **Clean and remove leakage:** 27 columns dropped (empty, duplicate, personal or geo, ID, and post-shipment fields). `Delivery Status`, `Days for shipping (real)`, `Days for shipment (scheduled)` and the shipping date are removed because they are only known after shipping.
3. **Engineer features:** the order date is split into year, month and day.
4. **Encode and scale:**
   - Frequency encoding for five location columns (city, state, country)
   - One-hot encoding for eight categorical columns
   - Standard scaling for numeric columns
5. **Train and compare** eight classifiers.
6. **Prune features:** nine low-signal fields are removed, leaving 17 features.
7. **Deploy** the saved pipeline with Flask on PythonAnywhere.

Outliers are kept because they represent real transactions.

## Results

F1 score of each model on the held-out 20% (full feature set):

| Model | F1 |
|---|---|
| XGBoost | 0.881 |
| Decision Tree | 0.843 |
| Random Forest | 0.697 |
| AdaBoost | 0.679 |
| KNN | 0.676 |
| Gradient Boosting | 0.673 |
| Logistic Regression | 0.668 |
| Linear SVC | 0.668 |

XGBoost (full feature set): accuracy 0.874, precision 0.912, recall 0.852.

After pruning to 17 features, the held-out F1 of the final XGBoost model rose to **0.924** (400 trees, max depth 15, learning rate 0.09).

## Project Structure

```
.
├── app.py                    # Flask web application
├── model.py                  # Data preparation, training and evaluation
├── model.pkl                 # Trained pipeline (frequency encoding, preprocessing, XGBoost)
├── frequency_mapping.pkl     # Saved frequency-encoding mapping
├── requirements.txt
├── Data/                     # Dataset CSV (needed only for retraining)
├── Notebook/                 # EDA and model comparison notebook
├── templates/                # index.html, predict.html, result.html
├── static/                   # style.css and images
└── docs/                     # Project presentation
```

## Setup and Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/FBL9207-source/Supply-Chain-Analytics-and-Late-Delivery-Risk-Prediction-.git
cd Supply-Chain-Analytics-and-Late-Delivery-Risk-Prediction-

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies (xgboost is required to load the model)
pip install -r requirements.txt
pip install xgboost

# 4. (Optional) Retrain the model; requires the dataset in Data/
python model.py

# 5. Start the web app
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## How to Use the App

1. Open the [live app](https://fabil.pythonanywhere.com/) and go to the prediction form.
2. Enter the order date and the order details.
3. Submit the form.
4. Read the result: late-delivery risk (Yes or No), the risk probability, and an order summary.

## Project Management

Tasks, progress and planning were tracked in Jira (project key `DCSC`): [open the Jira project](https://praveenbaby456-1794893027202.atlassian.net/jira/software/projects/DCSC/list).

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, Flask, HTML and CSS, Git and GitHub, Jira, PythonAnywhere.

## Limitations and Future Work

- Feature pruning was judged on the same held-out split; confirm it with cross-validation.
- Try a time-based split to better mimic real use.
- Add explainability (for example SHAP) and monitoring after deployment.
