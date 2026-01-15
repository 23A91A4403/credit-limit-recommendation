# Credit Limit Recommendation System

## Overview
This project develops a data-driven and explainable machine learning system to recommend optimal credit limits for customers. The objective is to balance financial institution profitability with risk mitigation while ensuring transparency and fairness in credit decisions.

The solution follows a complete end-to-end data science workflow, from data cleaning and feature engineering to predictive modeling, explainability, and business reporting.

---

## Methodology

### Data Preparation & Analysis
- Cleaned the dataset by handling missing values and outliers.
- Performed exploratory data analysis to understand customer spending, repayment behavior, and credit usage.
- Conducted statistical testing to validate differences between customer segments.

### Feature Engineering
Five behavioral features were engineered to capture customer behavior:
- Credit utilization ratio
- Payment to minimum payment ratio
- Installment purchase ratio
- Cash advance dependency
- Spending activity over tenure

These features improve the model’s ability to assess credit risk and profitability.

### Predictive Modeling
- Built a baseline Linear Regression model for benchmarking.
- Trained an advanced XGBoost Regressor to capture non-linear relationships.
- Evaluated models using Root Mean Squared Error (RMSE).
- Applied cross-validation to ensure robustness and generalizability.

### Model Explainability
- Used SHAP (SHapley Additive exPlanations) to interpret model predictions.
- Identified key drivers influencing credit limit recommendations.
- Generated global and individual-level explanations to ensure transparency.

---

## Dashboard
An interactive dashboard was built using Streamlit to explore customer data and model-driven credit limit recommendations.

### Run the dashboard locally
```bash
cd dashboard
streamlit run app.py

```
The dashboard allows stakeholders to:

- Select customers interactively  
- View customer information  
- See recommended credit limits  
- Understand the basis of model decisions  

---

## Key Insights

- Credit utilization, repayment behavior, and spending activity are the strongest drivers of credit limit recommendations.  
- Customers with consistent repayment patterns tend to receive higher recommended limits.  
- Heavy reliance on cash advances is associated with increased risk and lower recommendations.  

---

## Video Demo

A 2-3 minute video demo explaining the project workflow, dashboard, and final recommendations is available here:

📺 **YouTube Video Link:**  
https://youtu.be/8TyjQTHewy4?si=qt-LEf1ZVJRsndJX

---

## Conclusion

This project demonstrates how explainable machine learning can support data-driven credit policy decisions. The proposed system improves risk management, enhances profitability, and provides transparent justifications for credit limit recommendations.

