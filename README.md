# Breast Cancer Prediction App

A simple machine learning project that predicts whether a tumor is **malignant** or **benign** using a few medical measurements.

## Project Structure

```bash
ml-streamlit-simple/
├── app.py
├── train.py
├── model.joblib
├── requirements.txt
└── README.md
```

## Dataset Source

This project uses the **Breast Cancer Wisconsin Diagnostic Dataset** from scikit-learn:
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html

The dataset satisfies the assignment requirements because it contains more than 300 rows, multiple features, and a target column.

## Model Used

- **Logistic Regression**
- Preprocessing:
  - Fill missing values with `SimpleImputer`
  - Scale numeric data with `StandardScaler`
- Evaluation metric:
  - **Accuracy**

## How to Run Locally

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Train the model

```bash
python train.py
```

### 3) Run the Streamlit app

```bash
streamlit run app.py
```

## GitHub Upload

Create a public GitHub repository named:

```bash
ml-streamlit-simple
```

Then upload all project files.

## Deploy on Streamlit Cloud

1. Push the project to GitHub
2. Open Streamlit Community Cloud
3. Create a new app
4. Select your GitHub repo
5. Choose `app.py` as the main file
6. Deploy

## Deployed App Link

Add your deployed Streamlit link here after publishing.

## Screenshots

Add 1–2 screenshots of the running app with prediction results before submission.
