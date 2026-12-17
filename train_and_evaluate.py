import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Ensure output directories exist
os.makedirs("images", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Load Dataset (301 Indian used cars)
DATA_PATH = "data/car_data.csv"
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset with shape: {df.shape}")

# 2. Feature Engineering & Cleaning
# Extract brand from Car_Name
df["Brand"] = df["Car_Name"].str.split().str[0].str.lower()

# Calculate Car Age (using dataset max year or 2026 as reference)
reference_year = max(df["Year"].max(), 2026)
df["Car_Age"] = reference_year - df["Year"]

# Drop unused identifier columns
df_model = df.drop(columns=["Car_Name", "Year"])

# One-hot encode categorical columns
categorical_cols = ["Fuel_Type", "Seller_Type", "Transmission", "Brand"]
df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

# 3. Split Features and Target (Selling_Price in ₹ Lakhs)
X = df_model.drop(columns=["Selling_Price"])
y = df_model["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Initialize Models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42
    ),
}

def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return r2, rmse, mae, mape

# 5. Train & Compare Models
results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    r2, rmse, mae, mape = evaluate_model(y_test, y_pred)
    results.append(
        {"Model": name, "R2": r2, "RMSE": rmse, "MAE": mae, "MAPE (%)": mape}
    )

results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False)
print("\n=== Model Comparison ===")
print(results_df.to_string(index=False))

# Save best model (Random Forest)
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]
joblib.dump(best_model, "models/best_car_price_model.pkl")
print(f"\nSaved best model ({best_model_name}) to models/best_car_price_model.pkl")

# 6. Plot 1: Model Comparison (R² Score)
plt.figure(figsize=(8, 5))
bars = plt.bar(results_df["Model"], results_df["R2"], color=["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"])
plt.title("Model Comparison — R² Score", fontsize=14, fontweight="bold")
plt.ylabel("R² Score")
plt.ylim(0, 1.05)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f"{height:.3f}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("images/model_comparison.png", dpi=150)
plt.close()

# 7. Plot 2: Predicted vs. Actual Prices (Best Model)
best_preds = predictions[best_model_name]
plt.figure(figsize=(7, 6))
plt.scatter(y_test, best_preds, alpha=0.8, color="#2E86AB", edgecolors="k")
min_val, max_val = min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
plt.title(f"Predicted vs. Actual Prices ({best_model_name})", fontsize=14, fontweight="bold")
plt.xlabel("Actual Selling Price (₹ Lakhs)")
plt.ylabel("Predicted Selling Price (₹ Lakhs)")
plt.legend()
plt.tight_layout()
plt.savefig("images/predicted_vs_actual.png", dpi=150)
plt.close()

# 8. Plot 3: Feature Importance (Top 10)
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    top_features = importances.nlargest(10).sort_values()

    plt.figure(figsize=(8, 5))
    top_features.plot(kind="barh", color="#1B998B")
    plt.title(f"Top 10 Feature Importances ({best_model_name})", fontsize=14, fontweight="bold")
    plt.xlabel("Relative Importance")
    plt.tight_layout()
    plt.savefig("images/feature_importance.png", dpi=150)
    plt.close()

print("Charts saved successfully in images/")
