import pandas as pd
from scipy.stats import ks_2samp
import joblib

drift_results = []

reference_df = pd.read_csv("train_dataset_final1.csv")
production_df = pd.read_csv("production_data.csv")

common_columns = reference_df.select_dtypes(include="number").columns.intersection( production_df.select_dtypes(include="number").columns ) 
for column in common_columns:
    print(f"\n--- {column} ---") 
    print("Reference Mean:", reference_df[column].mean())
    print("Production Mean:", production_df[column].mean()) 

    print("Reference Median:", reference_df[column].median()) 
    print("Production Median:", production_df[column].median())
     
    print("Reference Std:", reference_df[column].std()) 
    print("Production Std:", production_df[column].std()) 
    
# 3. Compare missing-value percentages 
print("\n--- Missing Value Percentages ---") 
print("\nReference Data:") 
print((reference_df.isnull().mean() * 100).round(2))
print("\nProduction Data:") 
print((production_df.isnull().mean() * 100).round(2))

# Automatic Data Drift Detection using KS Test

print("\n========== DATA DRIFT DETECTION ==========")

for column in common_columns:
    reference_values = reference_df[column].dropna()
    production_values = production_df[column].dropna()

    if len(reference_values) > 0 and len(production_values) > 0:
        statistic, p_value = ks_2samp(
            reference_values,
            production_values
        )

        print(f"\nFeature: {column}")
        print(f"KS Statistic: {statistic:.4f}")
        print(f"P-value: {p_value:.4f}")

        if p_value < 0.05:
            result = "Result: Potential drift detected"
        else:
            result = "Result: No statistically significant drift detected"
        
        drift_results.append({
            "Feature": column,
            "KS Statistic": round(statistic, 4),
            "P-value": round(p_value, 4),
            "Result": result
        })
        
results_df = pd.DataFrame(drift_results)

print("\n========== DRIFT SUMMARY ==========")
print(results_df.to_string(index=False))

print("\n========== FINAL COUNT ==========")
print("Features tested:", len(results_df))
print(
    "Potential drift:",
    (results_df["P-value"] < 0.05).sum()
)
print(
    "No significant drift:",
    (results_df["P-value"] >= 0.05).sum()
)

# Prediction Monitoring

print("\n========== PREDICTION MONITORING ==========")

model = joblib.load("Credit_Default.pkl")

predictions = model.predict(production_df)

prediction_counts = pd.Series(predictions).value_counts().sort_index()

print("\nPrediction Counts : ",prediction_counts)

prediction_percentages = (
    prediction_counts / len(predictions) * 100).round(2)

print("\nPrediction Percentages:")
print(prediction_percentages)

# Reference  Prediction Monitoring

reference_features = reference_df.drop(columns=["Customer_ID", "next_month_default"],
                                       errors="ignore")

reference_predictions = model.predict(reference_features)

print("Reference Prediction Distribution:")

print((pd.Series(reference_predictions).value_counts(normalize=True) * 100).sort_index())
