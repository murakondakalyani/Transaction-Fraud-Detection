import pandas as pd

# Load your transactions
df = pd.read_excel("Purpose of Transaction 1.xlsx", sheet_name="Sheet1")

# Load the anomaly score map from CSV
score_df = pd.read_csv("score_map.csv")
score_map = dict(zip(score_df["Subdivision"], zip(score_df["Anomaly Score"], score_df["Risk Tier"])))

# Apply mapping
df["Anomaly Score"] = df["Subdivision"].map(lambda x: score_map.get(x, (None, None))[0])
df["Risk Tier"] = df["Subdivision"].map(lambda x: score_map.get(x, (None, None))[1])

# Save results
df.to_csv("transactions_scored.csv", index=False)

# ✅ Print quick stats to terminal
print("\n✅ Transactions scored and saved to 'transactions_scored.csv'")
print("\n📊 Risk Tier Counts:")
print(df["Risk Tier"].value_counts())
print("\nTotal Transactions:", len(df))
