# Credit Card Default Prediction

A machine learning project that predicts whether a customer is likely to default on their next credit card payment.

The project covers the complete workflow, from data preprocessing and model development to API creation, monitoring, containerization, cloud deployment, and CI/CD.

## Project Overview

Credit card default prediction is a classification problem where the goal is to predict whether a customer will default on their next payment based on demographic information, credit limit, previous payment history, billing amounts, and payment amounts.

A Decision Tree Classifier was trained and evaluated to perform the prediction.

## Dataset

The dataset contains customer information and historical credit card payment data.

### Features

- `LIMIT_BAL` - Credit limit
- `sex` - Customer gender
- `education` - Education level
- `marriage` - Marital status
- `age` - Customer age
- `pay_0` to `pay_6` - Previous payment status
- `Bill_amt1` to `Bill_amt6` - Previous billing amounts
- `pay_amt1` to `pay_amt6` - Previous payment amounts
- `AVG_Bill_amt` - Average billing amount
- `PAY_TO_BILL_ratio` - Payment-to-bill ratio

### Target

`next_month_default`

- `0` - No default
- `1` - Default

The `Customer_ID` column was removed before model training because it does not provide useful predictive information.

## Machine Learning Workflow

1. Data loading and inspection
2. Data cleaning
3. Handling missing values
4. Feature and target separation
5. Categorical and numerical feature identification
6. Train-test split
7. Data preprocessing
8. Model training
9. Model evaluation
10. Model selection
11. Model serialization using Joblib
12. API development using FastAPI
13. Frontend integration using Streamlit
14. Model versioning and experiment tracking using MLflow
15. Data drift monitoring
16. Production logging and error handling
17. Docker containerization
18. Cloud deployment
19. CI/CD setup using GitHub Actions

## Model

The final model used in the project is:

**Decision Tree Classifier**

Configuration:

- `max_depth = 4`
- `random_state = 42`

### Model Performance

| Metric | Score |
|---|---:|
| Training Accuracy | 84.25% |
| Testing Accuracy | 84.28% |

The final model was saved using Joblib and loaded by the FastAPI backend for making predictions.

## Application Architecture

The application follows this workflow:

```text
User
  ↓
Streamlit Interface
  ↓
FastAPI Backend
  ↓
Machine Learning Model
  ↓
Prediction
  ↓
Streamlit Interface
```

## Technologies Used

### Programming and Data Processing
- Python
- Pandas
- NumPy

### Machine Learning
- Scikit-learn
- Joblib
- MLflow

### API and Frontend
- FastAPI
- Pydantic
- Streamlit
- Requests

### Deployment and DevOps
- Docker
- GitHub
- GitHub Actions
- Render

### Monitoring
- Pandas
- SciPy
- Python Logging

## API Endpoints

The FastAPI backend provides the following endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API root |
| `/predict` | POST | Generates a customer default prediction |
| `/health` | GET | Checks API and model health |

### Live API Documentation

[Credit Default API – Swagger Documentation](https://credit-default-api-hiel.onrender.com/docs)

## Model Monitoring

The project includes monitoring functionality to examine:

- Changes in production data distributions.
- Missing value percentages.
- Statistical differences between reference and production data.
- Prediction distribution changes.

The Kolmogorov-Smirnov (KS) test is used to compare numerical data distributions.

## Production Logging and Error Handling

Python logging is implemented to record important production events, including:

- Prediction requests received.
- Predictions generated.
- Successful request completion.
- Prediction failures and exceptions.

The application also includes backend input validation using Pydantic and a health-check endpoint.

## MLflow Experiment Tracking

MLflow is used for:

- Tracking machine learning experiments.
- Logging model parameters.
- Recording training and testing metrics.
- Managing model versions through the Model Registry.

## Docker

The FastAPI application is containerized using Docker.

Build the Docker image:

```bash
docker build -t credit-default-api .
```

Run the container:

```bash
docker run -d -p 10000:10000 --name credit-default-container credit-default-api
```

Access the containerized API documentation:

```text
http://localhost:10000/docs
```

## CI/CD

GitHub Actions is used to automate project verification.

The workflow includes:

- Python environment setup.
- Dependency installation.
- Pytest execution.
- Python compilation checks.
- Docker image build verification.

## Live Demo

Frontend: [Credit Card Default Prediction](https://creditdefault-api-bqoru2pnezgs3vpd5buhus.streamlit.app/)

Backend API: [https://credit-default-api-hiel.onrender.com](https://credit-default-api-hiel.onrender.com/)

API Documentation: [https://credit-default-api-hiel.onrender.com/docs](https://credit-default-api-hiel.onrender.com/docs)

## How to Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Nihallllz/Credit_Default-api.git
cd Credit_Default-api
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the FastAPI Backend

```bash
uvicorn apiii:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Start the Streamlit Frontend

Open a new terminal in the same project directory.

```bash
streamlit run app.py
```

### 5. Use the Application

Enter the required customer information in the Streamlit interface and submit the form.

The application follows this flow:

**Streamlit → FastAPI → Machine Learning Model → Prediction → Streamlit**

The Streamlit frontend sends customer data to the FastAPI backend. FastAPI passes the data to the trained Decision Tree model, generates a prediction, and sends the result back to Streamlit.

## Project Repository

GitHub: https://github.com/Nihallllz/Credit_Default-api.git

---

**Project Status:** Production ML workflow implemented, containerized, deployed, and verified.
