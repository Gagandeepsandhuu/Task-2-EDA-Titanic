

# TASK 2 EXPLORATORY ANALYSIS 
# STEP3: Test Hypotheses and Validate Assumptions
# Dataset: Titanic DatasET

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv(r"C:\Users\91771\Desktop\alpha.py\Titanic-Dataset.csv")


print("TEST HYPOTHESES AND VALIDATE ASSUMPTIONS")



# Hypothesis 1
# Females have a higher survival rate than males.


print("\nHypothesis 1: Females survived more than males")

gender_survival = pd.crosstab(df['Sex'], df['Survived'])
print(gender_survival)

gender_survival.plot(kind='bar', figsize=(6,4))
plt.title("Gender vs Survival")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()


# Hypothesis 2
# First-class passengers survived more.


print("\nHypothesis 2: Passenger Class affects Survival")

class_survival = pd.crosstab(df['Pclass'], df['Survived'])
print(class_survival)

class_survival.plot(kind='bar', figsize=(6,4))
plt.title("Passenger Class vs Survival")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()


# Hypothesis 3
# Higher fare increases survival chances.


print("\nAverage Fare by Survival")
print(df.groupby('Survived')['Fare'].mean())

plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Fare', data=df)
plt.title("Fare vs Survival")
plt.show()
# Hypothesis 4
# Younger passengers survived more often.


print("\nAverage Age by Survival")
print(df.groupby('Survived')['Age'].mean())

plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Age', data=df)
plt.title("Age vs Survival")
plt.show()


# Survival Percentage


print("\nSurvival Percentage")

survival_percentage = df['Survived'].value_counts(normalize=True) * 100
print(survival_percentage)

plt.figure(figsize=(6,4))
survival_percentage.plot(kind='pie', autopct='%1.1f%%')
plt.title("Survival Percentage")
plt.ylabel("")
plt.show()


# Conclusions

print("CONCLUSIONS")
print("1. Female passengers had a higher survival rate than male passengers.")
print("2. First-class passengers survived more frequently than second- and third-class passengers.")
print("3. Passengers who paid higher fares had a better chance of survival.")
print("4. Younger passengers generally had a slightly higher survival rate.")
print("5. The hypotheses are supported by the statistical tables and visualizations.")

print("\nStep 4 Completed Successfully!")