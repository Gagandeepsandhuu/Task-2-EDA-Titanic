
# TASK 2: EXPLORATORY ANALYSIS 
#STEP 3:dentify Trends, Patterns and Anomalies
# Dataset: Titanic Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv(r"C:\Users\91771\Desktop\alpha.py\Titanic-Dataset.csv")


print("IDENTIFY TRENDS, PATTERNS AND ANOMALIES")



# 1. Survival Count

print("\nTrend 1: Survival Count")
print(df['Survived'].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()


# 2. Gender vs Survival

print("\nTrend 2: Gender vs Survival")
print(pd.crosstab(df['Sex'], df['Survived']))

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Gender vs Survival")
plt.show()


# 3. Passenger Class vs Survival
print("\nTrend 3: Passenger Class vs Survival")
print(pd.crosstab(df['Pclass'], df['Survived']))

plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Passenger Class vs Survival")
plt.show()


# 4. Age Distribution
plt.figure(figsize=(6,4))
plt.hist(df['Age'].dropna(), bins=20, edgecolor='black')
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()
# 5. Fare Distribution

plt.figure(figsize=(6,4))
plt.hist(df['Fare'], bins=20, edgecolor='black')
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()


# 6. Correlation Heatmap

plt.figure(figsize=(8,6))

numeric_df = df.select_dtypes(include='number')

sns.heatmap(numeric_df.corr(),
            annot=True,
            cmap='coolwarm')

plt.title("Correlation Heatmap")
plt.show()


# 7. Detect Outliers

plt.figure(figsize=(6,4))
sns.boxplot(x=df['Fare'])
plt.title("Outliers in Fare")
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x=df['Age'])
plt.title("Outliers in Age")
plt.show()

# Observations
print("OBSERVATIONS AS BELOW MENTIONED")


print("1. More passengers died than survived.")
print("2. Female passengers had a higher survival rate.")
print("3. First-class passengers survived more often.")
print("4. Most passengers were between 20 and 40 years old.")
print("5. Fare is positively related to survival.")
print("6. Fare contains some high-value outliers.")
print("7. Age also contains a few outliers.")

print("\nStep 3 Completed Successfully!")