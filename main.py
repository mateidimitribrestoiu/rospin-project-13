from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import json

app = FastAPI(title="ROSPIN 13 Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/metrics")
def get_main_metrics():
    try:
        with open("metrics.json", "r") as file:
            date_ml = json.load(file)
            return date_ml
    except FileNotFoundError:
        return {
            "lstm_accuracy": 0.0,
            "rf_accuracy": 0.0,
            "transformer_f1": 0.0,
            "train_parcels": 0
        }

@app.get("/api/class-performance")
def get_class_performance():
    return [
        {"crop": "Corn", "f1_score": 96.90, "status": "Optimal", "data": "32k parcels"},
        {"crop": "Wheat", "f1_score": 96.04, "status": "Optimal", "data": "Majority sample"},
        {"crop": "Rapeseed", "f1_score": 95.57, "status": "Optimal", "data": "Majority sample"},
        {"crop": "Sunflower / Orchards", "f1_score": 0.0, "status": "Critical", "data": "Under 10 parcels"}
    ]

@app.get("/api/early-season")
def get_early_season_simulation():
    return {
        "months": ["Jan", "Mar", "May", "Jul", "Sep", "Nov"],
        "estimated_accuracy": [30, 42, 55, 68, 75, 79]
    }
