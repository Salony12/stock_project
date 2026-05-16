from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.pipeline import Config, run
from src.monitor  import log_prediction, drift_report

app = FastAPI(title="Stock Prediction API — TCS.NS", version="1.0")

class PredictRequest(BaseModel):
    ticker: str = "TCS.NS"
    period: str = "2y"

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(req: PredictRequest):
    try:
        cfg = Config()
        cfg.TICKER = req.ticker
        cfg.PERIOD = req.period
        result = run(cfg)
        log_prediction(result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/drift")
def drift():
    return drift_report()
