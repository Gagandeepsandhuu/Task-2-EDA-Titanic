# TASK 2:EXPLORATORY DATA ANALYSIS(EDA)
#STEP 2:  Explore the Data Structure
# Dataset: Titanic Dataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv(r"C:\Users\91771\Desktop\alpha.py\Titanic-Dataset.csv")
# Load Dataset

print("EXPLORE THE DATA STRUCTURE")


# Display first 5 rows
print("\n1. First 5 Rows of the Dataset:")
print(df.head())

# Display last 5 rows
print("\n2. Last 5 Rows of the Dataset:")
print(df.tail())

# Dataset shape
print("\n3. Dataset Shape (Rows, Columns):")
print(df.shape)

rows, columns = df.shape
print(f"Rows    : {rows}")
print(f"Columns : {columns}")

# Column names
print("\n4. Column Names:")
print(df.columns.tolist())

# Data types
print("\n5. Data Types of Each Column:")
print(df.dtypes)

# Dataset information
print("\n6. Dataset Information:")
df.info()

# Summary statistics
print("\n7. Summary Statistics:")
print(df.describe())

# Missing values
print("\n8. Missing Values in Each Column:")
print(df.isnull().sum())

# Unique values
print("\n9. Number of Unique Values in Each Column:")
print(df.nunique())


print("DATA STRUCTURE EXPLORATION COMPLETED")