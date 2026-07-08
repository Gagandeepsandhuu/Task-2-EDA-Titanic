#TASK 2 : EXPLORATORY DATA ANALYSIS(EDA)
# MEANINGFUL QUESTION
#STEP 1

import pandas as pd

# Load Dataset
df = pd.read_csv(r"C:\Users\91771\Desktop\alpha.py\Titanic-Dataset.csv")

print("TASK 2: ASK MEANINGFUL QUESTIONS")


print("\nDataset Name: Titanic Dataset")
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nMeaningful Questions Before Analysis:")
print("1. How many passengers were on the Titanic?")
print("2. How many passengers survived and how many did not?")
print("3. Does gender (Male/Female) affect the survival rate?")
print("4. Does passenger class (1st, 2nd, 3rd) affect survival?")
print("5. Are younger passengers more likely to survive than older passengers?")
print("6. Did passengers who paid higher fares have a better chance of survival?")
print("7. Which embarkation port had the highest number of survivors?")
print("8. Is there any relationship between age and passenger class?")
print("9. Which columns contain missing values?")
print("10. Are there any duplicate records or outliers in the dataset?")

