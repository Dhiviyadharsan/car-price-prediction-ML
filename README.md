# 🚗 Car Price Prediction — End-to-End ML Project

An end-to-end machine learning project that predicts used-car resale prices in the Indian market (**₹ Lakhs**), covering data cleaning, feature engineering, multi-model benchmarking, and evaluation.

## Overview
- **Dataset:** 301 real used-car listings across Indian brands (Maruti, Toyota, Honda, Hyundai, and more).
- **Feature Engineering:** Derived `Car_Age` from manufacturing year, extracted brand names, and encoded categorical attributes (`Fuel_Type`, `Seller_Type`, `Transmission`, `Brand`).
- **Models Benchmarked:** Linear Regression, Decision Tree, Random Forest, and XGBoost.
- **Evaluation Metrics:** R², RMSE, MAE, and MAPE.

## Best Model Results (Random Forest)
| Metric | Score |
| :--- | :--- |
| **R² Score** | **0.964** |
| **RMSE** | **₹0.91 Lakh** |
| **MAE** | **₹0.61 Lakh** |
| **MAPE** | **16.7%** |

## Key Insight
**Present (ex-showroom) price** is by far the strongest predictor of resale value, followed by **car age** and **kilometers driven**—closely mirroring real-world used-car depreciation dynamics in India.

## Tech Stack
- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib

## Visualizations
- **Model Comparison:**
  ![Model Comparison](images/model_comparison.png)
- **Predicted vs. Actual Prices:**
  ![Predicted vs Actual](images/predicted_vs_actual.png)
- **Feature Importance:**
  ![Feature Importance](images/feature_importance.png)

## How to Run Locally
```bash
# 1. Clone the repository
git clone https://github.com/Dhiviyadharsan/car-price-prediction-ml.git
cd car-price-prediction-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the training and evaluation pipeline
python train_and_evaluate.py
```
