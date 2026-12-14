
import pandas as pd
import joblib

from pathlib import Path
from flask import Flask, render_template, request


app = Flask(__name__)



BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"

model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
accuracy = model_data["accuracy"]

print("Fruit classification model loaded successfully.")
print(f"Model Test Accuracy: {accuracy:.2f}%")


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    sweetness = ""
    sourness = ""
    weight_g = ""

    if request.method == "POST":

        sweetness = request.form.get("sweetness", "").strip()
        sourness = request.form.get("sourness", "").strip()
        weight_g = request.form.get("weight_g", "").strip()

        try:

            sweetness_value = float(sweetness)
            sourness_value = float(sourness)
            weight_value = float(weight_g)

            if not (0 <= sweetness_value <= 10):
                raise ValueError("Sweetness must be between 0 and 10.")

            if not (0 <= sourness_value <= 10):
                raise ValueError("Sourness must be between 0 and 10.")

            if not (50 <= weight_value <= 300):
                raise ValueError("Weight must be between 50 and 300 grams.")

            fruit_input = pd.DataFrame({
                "sweetness": [sweetness_value],
                "sourness": [sourness_value],
                "weight_g": [weight_value]
            })

            prediction = model.predict(fruit_input)

            result = {
                "fruit": prediction[0],
                "sweetness": sweetness_value,
                "sourness": sourness_value,
                "weight_g": weight_value,
                "accuracy": accuracy
            }

        except ValueError as e:

            error = str(e)

        except (TypeError, OverflowError):

            error = "Please enter valid numeric values."

    return render_template(
        "index.html",
        result=result,
        error=error,
        sweetness=sweetness,
        sourness=sourness,
        weight_g=weight_g,
        accuracy=accuracy
    )



if __name__ == "__main__":
    app.run(debug=True)
