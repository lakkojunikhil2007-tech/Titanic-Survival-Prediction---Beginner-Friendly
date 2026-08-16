# Titanic Survival Prediction

A Machine Learning web application that predicts whether a passenger would have survived the Titanic disaster based on passenger information.

This is a CLASSIC Machine Learning project every aspiring ML Engineer must do inorder to get a good idea on how the various ML models behave and perform on Titanic Survial DataSet.

The project demonstrates a complete Machine Learning workflow, from data preprocessing and feature engineering to model training, evaluation, and integration with a Flask web application.

## Project Overview

The Titanic dataset contains information about passengers who were aboard the RMS Titanic.

The objective of this project is to build a classification model that learns patterns from historical passenger data and predicts whether a passenger survived.

The prediction is based on passenger characteristics such as:

- Passenger Class
- Sex
- Age
- Fare
- Family Size
- Whether the passenger was traveling alone
- Age Group

## Objectives

- Preprocess and clean a real-world dataset
- Perform feature engineering
- Compare different classification models
- Evaluate model performance
- Tune the selected model
- Save the trained model
- Build a web interface for predictions
- Integrate the Machine Learning model with a Flask backend

## Tech Stack

### Programming Language

- Python

### Machine Learning and Data Processing

- Pandas
- NumPy
- Scikit-learn

### Web Development

- Flask
- HTML
- CSS
- JavaScript

### Model Persistence

- Joblib

### Development Tools

- VS Code
- Jupyter Notebook
- Git
- GitHub

## Project Structure

```text
Titanic survival/
│
├── screenshots/
│   ├── Home.png
│   └── Result.png
│
├── app.py
├── model.pkl
├── train_model.py
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── Titanic-Dataset.csv
│
└── README.md
````

The exact file structure may vary depending on the version of the project.

## Machine Learning Workflow

```text
Titanic Dataset
       |
       v
Data Cleaning
       |
       v
Feature Engineering
       |
       v
Feature Selection
       |
       v
Train-Test Split
       |
       v
Model Training
       |
       v
Model Evaluation
       |
       v
Hyperparameter Tuning
       |
       v
Save Trained Model
       |
       v
Flask Web Application
       |
       v
User Input
       |
       v
Survival Prediction
```

## Data Preprocessing

The original Titanic dataset contains several columns that are not directly required for prediction.

The data was cleaned and transformed before being provided to the Machine Learning models.

### Feature Engineering

#### FamilySize

Family size was calculated using the number of siblings/spouses and parents/children traveling with the passenger.

```text
FamilySize = SibSp + Parch + 1
```

#### IsAlone

A binary feature indicating whether the passenger was traveling alone.

```text
IsAlone = 1 → Traveling alone
IsAlone = 0 → Traveling with family
```

#### AgeGroup

Passengers were categorized into age groups based on their age.

The categories include:

```text
Child
Teen
Adult
Senior
```

These engineered features provide additional information that can help the classification model identify patterns in passenger survival.

## Model Performance

The project compares different classification approaches for predicting Titanic passenger survival.

| Model               | Accuracy |
| ------------------- | -------: |
| Logistic Regression |   81.01% |
| SVM (RBF Kernel)    |   81.56% |

The SVM with the RBF kernel achieved the highest accuracy among the compared models and was selected as the final model for the web application.

## SVM Configuration

The selected SVM configuration used:

* Kernel: RBF
* C: 6
* Gamma: `scale`
* Test Size: 20%
* Random State: 42

## SVM Classification Report

| Class               | Precision | Recall | F1-Score |
| ------------------- | --------: | -----: | -------: |
| Did Not Survive (0) |      0.80 |   0.91 |     0.85 |
| Survived (1)        |      0.85 |   0.68 |     0.75 |
| Overall             |      0.81 |   0.81 |     0.81 |

## Confusion Matrix

```text
[[96  9]
 [24 50]]
```

The confusion matrix can be interpreted as:

```text
                 Predicted
                 0      1

Actual  0       96      9
        1       24     50
```

This means:

* 96 passengers who did not survive were correctly classified.
* 9 passengers who did not survive were incorrectly classified as survivors.
* 24 passengers who survived were incorrectly classified as non-survivors.
* 50 passengers who survived were correctly classified.

## Final Machine Learning Model

The final model used in the web application is an SVM classifier with an RBF kernel.

The trained model is saved using Joblib and loaded by the Flask application when making predictions.

```python
import joblib

model = joblib.load("model.pkl")
```

## Web Application

The Flask application provides a web interface where users can enter passenger information.

The application:

1. Receives the user's input
2. Processes the input
3. Converts the input into the format expected by the model
4. Passes the processed data to the trained SVM model
5. Generates a survival prediction
6. Displays the prediction on the webpage

## Application Preview

### Main Interface

![Titanic Prediction Interface](screenshots/Home.png)

### Prediction Result

![Titanic Prediction Result](screenshots/Result.png)

The screenshots demonstrate the interaction between the user interface and the trained Machine Learning model.

## Example Predictions

### Example 1

```text
Passenger Class : 1
Sex             : Female
Age             : 24
Fare            : 80
Family Size     : 1
Traveling Alone : Yes
Age Group       : Adult
```

### Example 2

```text
Passenger Class : 3
Sex             : Male
Age             : 35
Fare            : 8
Family Size     : 1
Traveling Alone : Yes
Age Group       : Adult
```

The final prediction displayed for each input is generated by the trained Machine Learning model.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/lakkojunikhil2007-tech/Titanic-Survival-Prediction---Beginner-Friendly.git
```

### 2. Navigate to the Project Directory

```bash
cd Titanic-Survival-Prediction---Beginner-Friendly
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install pandas numpy scikit-learn flask joblib
```

If the project contains a `requirements.txt` file, use:

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

### 7. Open the Application

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

## Dataset

The project uses the classic Titanic dataset.

The dataset contains information about passengers including:

* Passenger class
* Sex
* Age
* Number of siblings and spouses
* Number of parents and children
* Passenger fare
* Survival status

The target variable is:

```text
Survived
```

where:

```text
0 → Did Not Survive
1 → Survived
```

## What I Learned

Through this project, I practiced:

* Data preprocessing using Pandas
* Handling categorical variables
* Feature engineering
* Train-test splitting
* Classification algorithms
* Model evaluation
* Hyperparameter tuning
* Comparing classification models
* Saving and loading Machine Learning models
* Flask application development
* Integrating a Machine Learning model with a web application
* Using Git and GitHub for project management

## Future Improvements

* Add prediction probability or confidence scores
* Compare additional classification algorithms
* Improve the user interface
* Add passenger data visualizations
* Deploy the application online
* Experiment with additional feature engineering
* Further optimize model hyperparameters
* Add automated model evaluation

## Author

**Nikhil Lakkoju**

B.Tech Student | Machine Learning and Software Development

## Repository

[GitHub Repository](https://github.com/lakkojunikhil2007-tech/Titanic-Survival-Prediction---Beginner-Friendly)


