import pandas as pd
df = pd.read_csv("credit_risk_dataset.csv")
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import clone


TARGET = 'loan_status'

X = df.drop(columns=[TARGET])
y = df[TARGET]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y 
)


numeric_selector = make_column_selector(dtype_include='number')
categorical_selector = make_column_selector(dtype_include=['object', 'category', 'bool'])


numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')), 
    ('scaler', StandardScaler())                      
])


categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  
    ('onehot', OneHotEncoder(
        handle_unknown='ignore',  
        min_frequency=0.01,        
        sparse_output=True         
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_selector),
        ('cat', categorical_transformer, categorical_selector),
    ],
    remainder='drop',   
    sparse_threshold=0.3  )  

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)   


feature_names = preprocessor.get_feature_names_out()

from sklearn.model_selection import RandomizedSearchCV
from catboost import CatBoostClassifier

model = CatBoostClassifier(
)




model.fit(X_train_processed, y_train)

predict = model.predict(X_test_processed)

from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

print("accuracy:", accuracy_score(predict, y_test))
print("precison:", precision_score(predict, y_test))
print("recall:  ", recall_score(predict, y_test))
print("f1:      ", f1_score(predict, y_test))
