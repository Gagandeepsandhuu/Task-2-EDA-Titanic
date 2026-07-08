
# TASK 2: EXPLORATORAY ANALYSIS
#  STEP 5: Detect Potential Data Issues
# Dataset: Titanic Dataset


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv(r"C:\Users\91771\Desktop\alpha.py\Titanic-Dataset.csv")

print("=" * 60)
print("DETECT POTENTIAL DATA ISSUES")
print("=" * 60)


# 1. Missing Values

print("\n1. Missing Values in Each Column")
print(df.isnull().sum())

plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()

# 2. Duplicate Records

print("\n2. Duplicate Records")
duplicates = df.duplicated().sum()
print("Number of Duplicate Rows:", duplicates)

# 3. Data Types


print("\n3. Data Types")
print(df.dtypes)
# 4. Outliers


plt.figure(figsize=(6,4))
sns.boxplot(x=df['Age'])
plt.title("Outliers in Age")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x=df['Fare'])
plt.title("Outliers in Fare")
plt.show()

# 5. Unique Values

print("\n5. Unique Values in Each Column")
print(df.nunique())


# 6. Missing Value Percentage


print("\n6. Missing Value Percentage")

missing_percent = (df.isnull().sum() / len(df)) * 100
print(missing_percent)

# 7. Summary of Data Issues


print("SUMMARY OF DATA ISSUES")

print("• Age column contains missing values.")
print("• Cabin column has a large number of missing values.")
print("• Embarked column contains a few missing values.")
print("• Fare column contains outliers.")
print("• Age column also contains some outliers.")
print("• Duplicate records (if any) should be removed before model training.")
print("• Categorical columns such as Sex and Embarked must be encoded before applying machine learning algorithms.")

print("\nStep 5 Completed Successfully!")