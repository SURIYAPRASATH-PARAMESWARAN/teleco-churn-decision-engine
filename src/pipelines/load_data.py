import pandas as pd

# 1) Read the CSV file
df = pd.read_csv("data/raw/telco_churn.csv")

# 2) Print first 5 rows (to confirm it loaded)
print(df.head())

# 3) Print shape (rows, columns)
print("\nShape:", df.shape)

# 4) Print column names
print("\nColumns:", df.columns.tolist())
