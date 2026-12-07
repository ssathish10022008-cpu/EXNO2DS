# EXNO 2 – EXPLORATORY DATA ANALYSIS (EDA)

## AIM:
To perform Exploratory Data Analysis on the given dataset.

**Name:** JEYAARIKARAN P  
**Register Number:** 212224240064

## EXPLANATION:
Exploratory Data Analysis (EDA) is used to examine the dataset, understand data distributions, identify outliers and anomalies, and discover relationships between variables using statistical and graphical techniques.

## ALGORITHM:

**STEP 1:** Import the required packages to perform Data Cleansing, Removing Outliers and Exploratory Data Analysis.

**STEP 2:** Replace the null values using mean, median or mode based on the dataset.

**STEP 3:** Use the boxplot method to analyze the outliers of the given dataset.

**STEP 4:** Remove the outliers using the Interquartile Range (IQR) method.

**STEP 5:** Use the countplot method to visualize categorical data.

**STEP 6:** Use the displot method to represent the univariate distribution of data.

**STEP 7:** Use the cross-tabulation method to analyze the relationship between multiple variables.

**STEP 8:** Use the heatmap method to visualize relationships between numerical variables.

## CODING AND OUTPUT

### 1. Importing Required Libraries and Loading the Dataset

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("titanic_dataset.csv")
df
```

<img width="1010" height="363" alt="Dataset" src="https://github.com/user-attachments/assets/39bb3a63-96b7-44f0-8f17-9c005b2c5127" />

### 2. Displaying Dataset Information

```python
df.info()
```

<img width="383" height="338" alt="Dataset Information" src="https://github.com/user-attachments/assets/766a2720-b8e1-4864-a91b-7e1d5bdee11c" />

### 3. Identifying Dataset Dimensions

```python
df.shape
```

<img width="117" height="45" alt="Dataset Shape" src="https://github.com/user-attachments/assets/bdfe36de-53cc-4079-8523-e1793e0a9dc8" />

### 4. Setting Passenger ID as Index and Generating Descriptive Statistics

```python
df.set_index("PassengerId", inplace=True)
df.describe()
```

<img width="585" height="253" alt="Descriptive Statistics" src="https://github.com/user-attachments/assets/09104b8f-4148-43d8-bf5f-f5964176205c" />

### 5. Identifying Unique Values in Each Column

```python
df.nunique()
```

<img width="165" height="220" alt="Unique Values" src="https://github.com/user-attachments/assets/1c4ce2bc-83ea-4bd8-b309-9fa7b9879cf1" />

### 6. Calculating Passenger Survival Counts

```python
df["Survived"].value_counts()
```

<img width="257" height="75" alt="Survival Counts" src="https://github.com/user-attachments/assets/cac5019e-2822-4a6e-891f-6a4dd131f3a5" />

### 7. Calculating Passenger Survival Percentages

```python
per = (df["Survived"].value_counts()/df.shape[0]*100).round(2)
per
```

<img width="297" height="73" alt="Survival Percentages" src="https://github.com/user-attachments/assets/8b003509-1e27-424f-bde7-ae4e40d67ab5" />

### 8. Visualizing Passenger Survival Using Countplot

```python
sns.countplot(data=df, x="Survived")
```

<img width="650" height="478" alt="Survival Countplot" src="https://github.com/user-attachments/assets/f1b21067-5efd-4fd9-8622-bbac7a9f9792" />

### 9. Displaying the Updated Dataset

```python
df
```

<img width="1007" height="415" alt="Updated Dataset" src="https://github.com/user-attachments/assets/501da5c2-1fe4-4ecc-b624-f1f85652a38a" />

### 10. Identifying Unique Passenger Classes

```python
df.Pclass.unique()
```

<img width="261" height="37" alt="Passenger Classes" src="https://github.com/user-attachments/assets/36a4d312-d750-4ded-a370-e77e4ae1fa53" />

### 11. Renaming the Sex Column to Gender

```python
df.rename(columns={'Sex':'Gender'}, inplace=True)
df
```

<img width="977" height="392" alt="Renamed Dataset" src="https://github.com/user-attachments/assets/027d6198-f7e5-4f19-9754-6d40f000c138" />

### 12. Visualizing Gender-wise Survival Using Categorical Plot

```python
sns.catplot(x="Gender", col="Survived", kind="count", data=df, height=5, aspect=.7)
```

<img width="735" height="536" alt="Gender-wise Survival" src="https://github.com/user-attachments/assets/83de211a-a4ca-47cc-a229-12bd536d95d7" />

### 13. Comparing Passenger Survival Based on Gender

```python
sns.catplot(x='Survived', hue="Gender", data=df, kind='count')
```

<img width="680" height="537" alt="Survival Comparison" src="https://github.com/user-attachments/assets/8e4f5d3d-c8c5-44c2-b58a-614aa15b29f9" />

### 14. Analyzing Age Distribution and Outliers Based on Survival

```python
df.boxplot(column="Age", by="Survived")
```

<img width="643" height="505" alt="Age Distribution Boxplot" src="https://github.com/user-attachments/assets/293ee151-b969-4ab6-8ae4-9c57ca30db16" />

### 15. Analyzing the Relationship Between Age and Fare Using Scatterplot

```python
sns.scatterplot(x=df["Age"], y=df["Fare"])
```

<img width="650" height="472" alt="Age and Fare Scatterplot" src="https://github.com/user-attachments/assets/267f02da-9e1a-423e-b3ec-b77535bb81ef" />

### 16. Visualizing the Joint Distribution of Age and Fare

```python
sns.jointplot(x="Age", y="Fare", data=df)
```

<img width="646" height="631" alt="Joint Distribution" src="https://github.com/user-attachments/assets/6c139894-417a-4455-b9ac-8a33017bb894" />

### 17. Analyzing Age Distribution Based on Passenger Class and Gender

```python
fig, ax1 = plt.subplots(figsize=(8,5))
sns.boxplot(ax=ax1, x="Pclass", y="Age", hue="Gender", data=df)
```

<img width="1422" height="507" alt="Passenger Class and Gender Boxplot" src="https://github.com/user-attachments/assets/ffe31df6-e812-4449-aae2-5609ef404755" />

### 18. Analyzing Numerical Feature Correlations Using Heatmap

```python
numerical_df = df.select_dtypes(include=['number'])
corr = numerical_df.corr()
sns.heatmap(corr, annot=True)
```

<img width="551" height="471" alt="Correlation Heatmap" src="https://github.com/user-attachments/assets/65caa5d5-c7c0-49f9-8e67-0ec20d498d01" />

### 19. Visualizing Pairwise Relationships Between Numerical Features

```python
sns.pairplot(df)
```

<img width="852" height="868" alt="Pairplot" src="https://github.com/user-attachments/assets/94afeac0-3b53-4d1f-9aa9- aad8388fb07" />

## RESULT:

Thus, Exploratory Data Analysis (EDA) was successfully performed on the Titanic dataset using Python libraries such as Pandas, NumPy, Matplotlib and Seaborn. The data distributions, statistical characteristics, survival patterns, outliers and relationships between variables were analyzed and visualized using various statistical and graphical techniques.
