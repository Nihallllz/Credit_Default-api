import pandas as pd
import joblib
import os 
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import logging

log_file = Path(__file__).resolve().parent / "production.log"

logger = logging.getLogger("production")
logger.setLevel(logging.INFO)

if not logger.handlers:
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    console_handler = logging.StreamHandler()

    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

app = FastAPI()

model = joblib.load("Credit_Default.pkl")
@app.get("/")
def home():
    return {"message": "Credit Default API is running"}

class Customer(BaseModel):
    age: int = Field(ge=21, le=79)
    LIMIT_BAL: float = Field(ge=10000)

    sex: int = Field(ge=0, le=1)
    education: int = Field(ge=0, le=6)
    marriage: int = Field(ge=0, le=3)

    Bill_amt1: float
    Bill_amt2: float
    Bill_amt3: float
    Bill_amt4: float
    Bill_amt5: float
    Bill_amt6: float

    pay_amt1: float
    pay_amt2: float
    pay_amt3: float
    pay_amt4: float
    pay_amt5: float
    pay_amt6: float

    AVG_Bill_amt: float
    PAY_TO_BILL_ratio: float

    pay_0: int = Field(ge=-2, le=8)
    pay_2: int = Field(ge=-2, le=8)
    pay_3: int = Field(ge=-2, le=8)
    pay_4: int = Field(ge=-2, le=8)
    pay_5: int = Field(ge=-2, le=8)
    pay_6: int = Field(ge=-2, le=8)

@app.post("/predict")
def predict(customer: Customer):

    try:
        # raise RuntimeError("Test error handling")
    
        
        logger.info("Prediction request received")

        customer_data = customer.model_dump()
        customer_df = pd.DataFrame([customer_data])

        prediction = model.predict(customer_df)

        # Save production input data
        customer_df.to_csv(
            "production_data.csv",
            mode="a",
            header=not os.path.exists("production_data.csv"),
            index=False
        )

        logger.info(f"Prediction generated: {prediction[0]}")
        logger.info("Prediction request completed successfully")

        return {
            "prediction": int(prediction[0])
        }

    except Exception:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )

@app.get("/health")
def helrh_check():
    return {
        "status" : "healthy",
        "model_loaded" : model is not None
    }

# python -m uvicorn apiii:app --reload