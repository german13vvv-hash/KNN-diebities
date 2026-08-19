import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

#1. import libraries and data

df = pd.read_csv("/content/diabetes_data.csv")
df.head()
df.shape


#2. assign the data to x(input) and y(output)

x = df.drop(columns=["diabetes"])
y = df["diabetes"]


#3. split and test data and train data


x_train, x_test, y_train, y_test = train_test_split(x, y,random_state=50, test_size=0.2, stratify=y)


#4.  Scaling


scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


#5. training the model


model = KNeighborsClassifier(n_neighbors=9)
model.fit(x_train_scaled, y_train)

#6.check the results of the model
