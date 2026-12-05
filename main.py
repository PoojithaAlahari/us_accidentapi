
from math import cos, radians
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fastapi.middleware.cors import CORSMiddleware
app = FastAPI(title="AVERRA model service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

HERE = Path(__file__).parent
severity_model = joblib.load(HERE / "best_severity_model2.pkl")
prep = joblib.load(HERE / "preprocessing2.pkl")
imputer, scaler, features = prep["imputer"], prep["scaler"], prep["features"]
clusters_file = joblib.load(HERE / "kmeans_clusters2.pkl")
kmeans, cluster_columns = clusters_file["kmeans"], clusters_file["cluster_idx"]
cluster_profiles = pd.read_csv(HERE / "cluster_profiles.csv")
cells = pd.read_csv(HERE / "priority_locations.csv")

PROFILE = dict(zip(cluster_profiles["Cluster"], cluster_profiles["Profile"]))
SEVERITY_LABEL = {1: "Low", 2: "Moderate", 3: "High", 4: "Very High"}
RISK_LEVEL = {1: "Low", 2: "Medium", 3: "High", 4: "Critical"}
RECOMMENDATION = {"Critical": "Immediate high-priority resource allocation recommended.", "High": "High resource allocation recommended.",
                  "Medium": "Moderate resource allocation recommended."}

# /clusters never changes, so it is built once
CELL_COLUMNS = ["Cell_Lat", "Cell_Lng", "Accidents", "S", "D", "Main_Cluster", "State", "Priority_Score", "Priority_Level"]
def records(table):
    """Table rows as plain dicts, with missing values as None so they can be sent as JSON."""
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")


CLUSTERS = {"profiles": records(cluster_profiles), "cells": records(cells[[c for c in CELL_COLUMNS if c in cells.columns]])}



class Accident(BaseModel):
    latitude: float = Field(default=37.77, ge=-90, le=90)
    longitude: float = Field(default=-122.41, ge=-180, le=180)

    state_group: str = "CA"
    weather_group: str = "Rain"

    humidity: float = Field(default=85, ge=0, le=100)
    pressure: float = Field(default=29.5, gt=0)
    wind_speed: float = Field(default=18, ge=0)

    hour: int = Field(default=18, ge=0, le=23)
    weekday: int = Field(default=5, ge=0, le=6)

    amenity: int = Field(default=0, ge=0, le=1)
    junction: int = Field(default=1, ge=0, le=1)
    station: int = Field(default=0, ge=0, le=1)
    stop: int = Field(default=0, ge=0, le=1)

def nearest_cell(lat, lng, state):
    """The priority cell closest to the point (great-circle distance), preferring cells in the same state."""
    near = cells[cells["State"].astype(str).str.upper() == state]
    near = near if len(near) else cells
    p, q = radians(lat), radians(lng)
    cell_lat, cell_lng = np.radians(near["Cell_Lat"].to_numpy()), np.radians(near["Cell_Lng"].to_numpy())
    closeness = np.sin((cell_lat - p) / 2) ** 2 + cos(p) * np.cos(cell_lat) * np.sin((cell_lng - q) / 2) ** 2   # haversine, smaller = nearer
    return near.iloc[closeness.argmin()]


def actions(severity, a, priority):
    found = []
    if severity >= 3:
        found.append("Increase traffic safety monitoring.")
    if a.junction == 1:
        found.append("Inspect nearby junctions.")
    if a.hour in (7, 8, 9, 16, 17, 18, 19):
        found.append("Increase traffic monitoring during rush hours.")
    if a.weather_group in ("Rain", "Snow", "Fog", "Thunderstorm"):
        found.append("Issue weather-related driving safety alerts.")
    if priority in ("Critical", "High"):
        found.append("Prioritize inspection and safety resources.")
    return found or ["Continue routine road safety monitoring."]


@app.post("/predict")
def predict(a: Accident):
    state = a.state_group.upper()
    row = dict.fromkeys(features, 0.0)
    for column, value in {"Start_Lat": a.latitude, "Start_Lng": a.longitude, "Humidity(%)": a.humidity, "Pressure(in)": a.pressure,
                          "Wind_Speed(mph)": a.wind_speed, "Hour": a.hour, "Weekday": a.weekday, "Amenity": a.amenity,
                          "Junction": a.junction, "Station": a.station, "Stop": a.stop}.items():
        if column in row:
            row[column] = value
    for column in ("Weather_Group_" + a.weather_group, "State_Group_" + state):   # one-hot columns
        if column not in row:
            raise HTTPException(400, f"Unsupported value: {column}")
        row[column] = 1
    x = scaler.transform(imputer.transform(pd.DataFrame([row], dtype=float)))

    severity = int(severity_model.predict(x)[0])
    confidence = float(severity_model.predict_proba(x)[0].max())
    cluster = int(kmeans.predict(x[:, cluster_columns])[0])
    cell = nearest_cell(a.latitude, a.longitude, state)
    priority = str(cell["Priority_Level"])

    return {
        "accident_prediction": {"predicted_severity": severity, "severity_label": SEVERITY_LABEL.get(severity, "Unknown"),
                                "model": "Decision Tree (Gini)", "prediction_confidence": confidence},
        "risk_assessment": {"risk_cluster": cluster, "risk_profile": PROFILE.get(cluster), "risk_level": RISK_LEVEL.get(severity, "Low")},
        "location_intelligence": {"priority_level": priority, "priority_score": float(cell["Priority_Score"]),
                                  "historical_accidents": int(cell["Accidents"])},
        "resource_prioritization": {"recommendation": RECOMMENDATION.get(priority, "Routine resource allocation recommended."),
                                    "recommended_actions": actions(severity, a, priority)},
    }


@app.get("/clusters")
def clusters():
    return CLUSTERS

@app.get("/")
def home():
    return {
        "message": "Welcome to AVERRA API",
        "status": "Running",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "severity_model": "loaded",
        "kmeans_model": "loaded",
        "preprocessing": "loaded"
    }
