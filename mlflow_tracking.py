import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("Credit Default Prediction")

df = pd.read_csv("train_dataset_final1.csv")

df = df.dropna(subset=["age"])

X = df.drop(columns=["Customer_ID", "next_month_default"])
y = df["next_month_default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# for depth in [3, 4, 6]:

model = DecisionTreeClassifier(
    max_depth= 6,
    random_state=42
)

model.fit(X_train, y_train)

train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)

train_accuracy = accuracy_score(y_train, train_prediction)
test_accuracy = accuracy_score(y_test, test_prediction)

print("Training Accuracy : ", train_accuracy)
print("testing Accuracy : ", test_accuracy)

with mlflow.start_run():
    mlflow.log_param("model", "DecisionTreeClassifier")
    mlflow.log_param("max_depth", 6)
    mlflow.log_param("random_state", 42)

    # Log metrics
    mlflow.log_metric("training_accuracy", train_accuracy)
    mlflow.log_metric("testing_accuracy", test_accuracy)

    # Log trained model
    model_info = mlflow.sklearn.log_model(
    sk_model=model,
    name="decision_tree_model",
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)
    registered_model = mlflow.register_model(
    model_uri=model_info.model_uri,
    name="CreditDefaultModel"
)

    print("Registered Model:", registered_model.name)
    print("Model Version:", registered_model.version)

    print("Experiment logged successfully!")

loaded_model = mlflow.sklearn.load_model(model_info.model_uri)

print("Model loaded successfully!")

# Make predictions using loaded model
predictions = loaded_model.predict(X_test)

print("Predictions:", predictions[:10])