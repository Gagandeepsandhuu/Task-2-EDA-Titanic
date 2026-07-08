import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv(r"C:\Users\91771\Desktop\task2.py\archive (16)\Titanic-Dataset.csv")

print("Dataset Loaded Successfully")
  #.............. explore the whole data structure as below...........
  
  #Display First 5 Rows
print(df.head())

#Shape of Dataset
print("Shape of Dataset:")
print(df.shape)

#Column Names
print("\nColumns:")
print(df.columns)

#Data Types
print("Data Types:")
print(df.info())

#Statistical Summary
print("Summary Statistics:")
print(df.describe())

#  Check Missing Values
print("Missing Values:")
print(df.isnull().sum())

#Visualization
plt.figure(figsize=(8,5))
sns.heatmap(df.isnull(), cbar=False)
plt.title("Missing Values Heatmap")
plt.show()


# Check Duplicate Records
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Class Distribution (Survival)
sns.countplot(x='Survived', data=df)
plt.title("Survival Distribution")
plt.show()

# Gender Distribution
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.show()

#Survival by Gender
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

#Passenger Class Distribution
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Distribution")
plt.show()

# Survival by Passenger Class
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# Fare Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.show()

# Correlation Analysis

#First convert categorical columns:

numeric_df = df.select_dtypes(include=['number'])

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# Outlier Detection
plt.figure(figsize=(8,5))
sns.boxplot(x=df['Fare'])
plt.title("Fare Outliers")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x=df['Age'])
plt.title("Age Outliers")
plt.show()

#............... Hypothesis Testing................
#Hypothesis 1

#Females were more likely to survive than males.

survival_gender = pd.crosstab(df['Sex'], df['Survived'])
print(survival_gender)

#Hypothesis 2

#First-class passengers were more likely to survive.

survival_class = pd.crosstab(df['Pclass'], df['Survived'])
print(survival_class)
# ...................data isssue ..................


#Detect Data Issues
print(df.isnull().sum())
print(df.duplicated().sum())

sns.boxplot(x=df['Fare'])
plt.title("Fare Outliers")
plt.show()