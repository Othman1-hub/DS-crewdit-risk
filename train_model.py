import joblib
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

data = pd.read_csv("data/german.data", sep=" ", header=None)

features = pd.DataFrame({
    "age": data[12],
    "credit_amount": data[4],
    "duration_months": data[1],
    "employment_years": data[6].map({"A71": 0, "A72": 0.5, "A73": 2, "A74": 5, "A75": 8}),
    "checking_account": data[0].map({"A11": "negative", "A12": "low", "A13": "high", "A14": "none"}),
    "savings": data[5].map({"A61": "low", "A62": "medium", "A63": "medium", "A64": "high", "A65": "unknown"}),
    "housing": data[14].map({"A151": "rent", "A152": "own", "A153": "free"}),
})
bad_credit = (data[20] == 2).astype(int)

x_train, x_test, y_train, y_test = train_test_split(
    features, bad_credit, test_size=0.2, random_state=42, stratify=bad_credit
)

model = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(), ["checking_account", "savings", "housing"]),
        remainder=StandardScaler(),
    ),
    LogisticRegression(max_iter=1000),
)
model.fit(x_train, y_train)

print("Test accuracy:", accuracy_score(y_test, model.predict(x_test)))
joblib.dump(model, "credit_model.joblib")
print("Saved credit_model.joblib")
