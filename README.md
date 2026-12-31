# Heart Disease Prediction API

A machine learning API built with **FastAPI**, **scikit-learn**, and **Docker** to predict the probability of heart disease. Deployed live on **Render**.

## Live Deployment
- **Base URL:** https://heart-disease-api-wtog.onrender.com
- **Swagger UI (`/docs`):** https://heart-disease-api-wtog.onrender.com/docs

> **Note:** Deployed on Render's free tier, so the first request after inactivity may take ~50 seconds to wake up the server.

## Project Structure
- `app/main.py` — FastAPI application and endpoints (`/health`, `/info`, `/predict`)
- `app/schemas.py` — Pydantic request and response schemas
- `model/heart_model.joblib` — Trained scikit-learn pipeline (`StandardScaler` + `LogisticRegression`)
- `train.py` — Model training script
- `Dockerfile` & `docker-compose.yml` — Containerization setup
- `requirements.txt` — Python dependencies

## API Endpoints
- `GET /health` — Health check
- `GET /info` — Model metadata and information
- `POST /predict` — Predict heart disease risk from patient features

### Example Request (`POST /predict`)
```json
{
  "age": 1,
  "sex": 1,
  "cp": 3,
  "trestbps": 50,
  "chol": 80,
  "fbs": 1,
  "restecg": 2,
  "thalach": 40,
  "exang": 1,
  "oldpeak": 10,
  "slope": 2,
  "ca": 4,
  "thal": 3
}
