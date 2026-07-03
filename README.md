# Edtech Solution DS Task 16 - Model Deployment Basic

## Task

Deploy a trained machine learning model using a simple web interface.

## Objective

The objective is to bridge the gap between model training and real-world usage by saving a model with Pickle, loading it in a web app, accepting user input, and displaying a prediction.

## What I Did

- Created a loan approval dataset.
- Trained a Logistic Regression model using NumPy.
- Saved the trained model as a Pickle file.
- Built a Flask web app for prediction.
- Added a fallback HTTP server so the app can run even if Flask is not installed.
- Created a form where users can enter applicant details.
- Loaded the Pickle model and displayed prediction output.
- Added an API endpoint `/api/predict`.
- Added deployment report and interview questions.

## Files Included

- `train_model.py` - trains and saves the model
- `app.py` - web app for deployment
- `loan_approval_dataset.csv` - dataset
- `models/loan_approval_model.pkl` - Pickle model file
- `model_metrics.json` - model evaluation metrics
- `static/style.css` - web app styling
- `deployment_report.txt` - project report
- `interview_questions.md` - interview questions and answers
- `requirements.txt` - required libraries

## How to Run

First train and save the model:

```bash
python train_model.py
```

Then start the app:

```bash
python app.py
```

Open:

```text
http://localhost:5000
```

## API Usage

Endpoint:

```text
POST /api/predict
```

Example JSON:

```json
{
  "age": 32,
  "income": 72000,
  "credit_score": 710,
  "loan_amount": 180000,
  "existing_debt": 25000,
  "years_employed": 6,
  "missed_payments": 0
}
```

## Final Outcome

The trained model is deployed through a web interface. Users can enter values, submit the form, and see whether the loan application is predicted as Approved or Rejected.
