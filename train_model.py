
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, confusion_matrix


df = pd.DataFrame({
    "sweetness": [
        2, 3, 3, 4, 4, 5, 3, 4,
        6, 7, 7, 8, 8, 9, 6, 7,
        5, 6, 7, 8, 8, 9, 7, 6
    ],

    "sourness": [
        9, 8, 7, 8, 7, 6, 9, 6,
        3, 2, 3, 2, 1, 1, 4, 3,
        4, 3, 2, 3, 2, 1, 4, 2
    ],

    "weight_g": [
        85, 90, 100, 110, 95, 105, 115, 120,
        140, 150, 155, 160, 170, 180, 135, 145,
        170, 190, 200, 210, 220, 230, 195, 185
    ],

    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})


print("========== FRUIT DATASET ==========")
print(df)
print("\nTotal records:", len(df))


X = df[["sweetness", "sourness", "weight_g"]]
y = df["fruit"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))



model = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

print("\nDecision Tree training completed successfully.")



y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) * 100

print("\n========== MODEL EVALUATION ==========")

print("Actual labels:", y_test.tolist())
print("Predicted labels:", y_pred.tolist())

print(f"Test Accuracy: {accuracy:.2f}%")



class_names = ["Apple", "Lemon", "Orange"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=class_names
)

print("\n========== CONFUSION MATRIX ==========")
print("Class Order:", class_names)
print(cm)


print("\n========== DECISION TREE RULES ==========")

tree_rules = export_text(
    model,
    feature_names=["sweetness", "sourness", "weight_g"]
)

print(tree_rules)



os.makedirs("model", exist_ok=True)

model_data = {
    "model": model,
    "accuracy": accuracy
}

joblib.dump(model_data, "model/model.joblib")

print("\n========== MODEL SAVING ==========")
print("Model and accuracy saved successfully.")
print("Location: model/model.joblib")
