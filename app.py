import pickle
import numpy as np
from flask import Flask, request, render_template

# Load the model
model = pickle.load(open("model.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data
    features = [float(x) for x in request.form.values()]
    final_features = np.array(features).reshape(1, -1)

    # Predict
    prediction = model.predict(final_features)[0]

    return render_template("index.html", prediction_text=f"Predicted Salary: ₦{prediction:,.2f}")

if __name__ == "__main__":
    app.run(debug=True)
