# Customer Churn Prediction App

This project predicts whether a telecom customer is likely to leave the company using a trained machine learning model. We have used the telecommunication customer churn IBM Dataset for training.

## Requirements

- Python 3.9 or above
- pip
- The trained model file `best_churn_model.pkl`

## Installation

Clone the repository:

```bash
git clone https://github.com/ShaheerS171/AI-Project
cd AI-Project
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the App

Make sure `app.py` and `best_churn_model.pkl` are in the project folder.

Run the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Enter the customer's information in the form.
2. Click the prediction button.
3. View the predicted churn result.
4. Check the churn probability and visualizations.

## Project Files

- `app.py` - Streamlit application.
- `best_churn_model.pkl` - Trained machine learning model.
- `requirements.txt` - Required Python libraries.
- `README.md` - Project instructions.
