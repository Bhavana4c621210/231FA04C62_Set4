
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("set4_air_quality.csv")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nData Types:")
print(df.dtypes)

print("\nSummary Statistics:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nAir Quality Distribution:")
print(df["air_quality"].value_counts())

# Category distribution
sns.countplot(data=df, x="air_quality")
plt.title("Air Quality Distribution")
plt.tight_layout()
plt.savefig("outputs/air_quality_distribution.png")
plt.close()

# Environmental feature relationship
feature = next(
    col for col in df.select_dtypes(include="number").columns
)

sns.boxplot(data=df, x="air_quality", y=feature)
plt.title(f"{feature} vs Air Quality")
plt.tight_layout()
plt.savefig("outputs/feature_relationship.png")
plt.close()

print("\nEDA Completed Successfully!")
