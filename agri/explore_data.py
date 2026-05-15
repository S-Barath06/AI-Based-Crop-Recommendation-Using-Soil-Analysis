import pandas as pd

# Load dataset
df = pd.read_csv("data/crop_recommendation.csv")

# Show basic info
print("✅ Dataset loaded successfully!\n")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Check unique crops
print("\nUnique crops:", df['label'].unique())
print("\nNumber of unique crops:", df['label'].nunique())
