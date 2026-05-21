import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import joblib
import mlflow
import mlflow.sklearn

# MLflow experiment name
mlflow.set_experiment("Loan_Approval_Project")

with mlflow.start_run():

    # Simple dataset (0 = Rejected, 1 = Approved)
    data = {
        "income": [2000, 3000, 4000, 5000, 6000, 7000],
        "loan_amount": [500, 1000, 1500, 2000, 2500, 3000],
        "credit_history": [0, 1, 1, 1, 0, 1],
        "approved": [0, 0, 1, 1, 0, 1]
    }

    df = pd.DataFrame(data)

    X = df[["income", "loan_amount", "credit_history"]]
    y = df["approved"]

    model = DecisionTreeClassifier()
    model.fit(X, y)

    # accuracy (just for demo)
    accuracy = model.score(X, y)

    # log to MLflow
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "model")

    # save model locally
    joblib.dump(model, "model.pkl")

    print("Model trained successfully!")