# preprocess.py
import pandas as pd

# Load dataset
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("\nAvailable columns in dataset:")
print(df.columns.tolist())

# Updated feature list (MATCHES DATASET)
features = [
    "URLLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL"
]

# Check missing columns
missing = [col for col in features if col not in df.columns]

if missing:
    print("\nMissing columns:", missing)
    exit()

# Ensure label exists
if "label" not in df.columns:
    print("\n'label' column missing")
    exit()

# Select only required columns
df = df[features + ["label"]]

# Save cleaned dataset
df.to_csv("cleaned.csv", index=False)

print("\nCleaned dataset saved successfully as cleaned.csv")