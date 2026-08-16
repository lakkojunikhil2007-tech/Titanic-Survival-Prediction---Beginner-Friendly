from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("titanic_svm_model.pkl")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get inputs
    pclass = int(request.form["pclass"])
    age = float(request.form["age"])
    fare = float(request.form["fare"])

    sex = request.form["sex"]

    sibsp = int(request.form["sibsp"])
    parch = int(request.form["parch"])

    embarked = request.form["embarked"]

    # Feature Engineering
    family_size = sibsp + parch + 1

    is_alone = 1 if family_size == 1 else 0

    # Age Group
    if age <= 12:
        age_group = 0
    elif age <= 20:
        age_group = 1
    elif age <= 40:
        age_group = 2
    elif age <= 60:
        age_group = 3
    else:
        age_group = 4

    # Sex Encoding
    sex_female = 1 if sex == "female" else 0
    sex_male = 1 if sex == "male" else 0

    # Embarked Encoding
    embarked_C = 1 if embarked == "C" else 0
    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    # Final Feature Vector
    features = np.array([[
        pclass,
        age,
        sibsp,
        parch,
        fare,
        sex_female,
        sex_male,
        embarked_C,
        embarked_Q,
        embarked_S,
        family_size,
        is_alone,
        age_group
    ]])

    # Scale features
    features = scaler.transform(features)

    # Predict
    prediction = model.predict(features)

    # Probability
    probability = model.predict_proba(features)[0][1]

    # Result
    if prediction[0] == 1:
        result = "Likely Survived"
    else:
        result = "Likely Did Not Survive"
        
    return render_template(
    "index.html",

    prediction_text=result,

    probability_text=f"Survival Probability: {probability * 100:.2f}%",

    pclass=pclass,
    age=age,
    fare=fare,
    sex=sex,
    sibsp=sibsp,
    parch=parch,
    embarked=embarked
)

if __name__ == "__main__":
    app.run(debug=True)