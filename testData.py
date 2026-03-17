import pandas as pd

df = pd.read_csv("cleaned.csv")

# Legit sample
print("Legit:")
print(df[df["label"] == 1].sample(1))

# Phishing sample
print("\nPhishing:")
print(df[df["label"] == 0].sample(1))