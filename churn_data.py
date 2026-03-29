import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
import pickle
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report



#Data Loading and understanding
df= pd.read_csv("churn_data.csv")
df.head()
pd.set_option("display.max_columns",None)
#We are checking nan values in data set in this data set no nan values are there
print(df.info())

#droppinf customer id column as this is not required for modelling
df= df.drop(columns="customerID")
print(df.head(2))
numerical_features= df[["tenure","MonthlyCharges","TotalCharges"]]
#printing the unique values in all the coulums
for col in df.columns:
    if col not in numerical_features:
        print(col,df[col].unique())
        print("-"*50)

#checking if any col have null values or space in objects
missing_counts = df.apply(lambda x: x.isna() | (x == ' ')).sum()
print(missing_counts)

# Convert empty strings to NaN first, then fill with 0 and convert to float
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", pd.NA))
df["TotalCharges"] = df["TotalCharges"].fillna(0)

#checking the class distribution of target column
print(df["Churn"].value_counts())

#Insights
#customer id is removed as it is not required for modelling
#No missing values in data_set
#Missing values in total charges is replaces with 0 as tenure*monthCharges and first month customers dont have any total charges
#Class imbalances identifies in the target colmn

#Basic EDA Analysis

#df.describe work on numerical features
print(df.describe())

#Numerical Feature analysis
#distribution of numerical features

plt.figure(figsize=(5,3))
sns.histplot(df.MonthlyCharges,kde=True)
plt.show()

#FeatureScaling or StdScaling not required for tree based models

#box plot for numerical features
plt.figure(figsize=(5,3))
sns.boxplot(y=df.MonthlyCharges)

plt.show()

#Categorical Features Analysis
#countPlot to check Feature Imbalances
categorical_cols= df.select_dtypes(include="object").columns.to_list()
categorical_cols = ["SeniorCitizen"] + categorical_cols

# for col in categorical_cols:
#     plt.figure(figsize=(5,3))
#     sns.countplot(x=df[col])
#     plt.title("Count Plot of {col}")
#     plt.show()


#DataPreprocessing Label Encoding of target column
df["Churn"]= df["Churn"].replace({"Yes":1, "No":0})
print(df["Churn"].value_counts())

#label encoding of categorical features
categorical_cols= df.select_dtypes(include="object").columns.to_list()


encoder={}

#apply label encoding to store the encoders
for col in categorical_cols:
    Labelencoder=LabelEncoder()
    df[col]=Labelencoder.fit_transform(df[col])
    encoder[col]=Labelencoder

print(df.head(3))


#Training and testing datasplit
X= df.drop(columns="Churn")
y= df["Churn"]

print(X, y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(y_train.value_counts())

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

#Evaluate 
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.show()

#  Save model

y_prob = model.predict_proba(X_test)
churn_percentage = y_prob[:, 1] * 100
results = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred,
    'Churn Probability (%)': churn_percentage.round(2)
})

print(results.head(10))