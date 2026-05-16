"""
AWS Lambda — daily EventBridge trigger (6am UTC).
Calls /predict → logs result → checks /drift → alerts if PSI > 0.2
Set env var: API_URL = http://YOUR_ECS_OR_K8S_IP
"""
import json, urllib.request, os

API_URL = os.environ["API_URL"]

def lambda_handler(event, context):
    # 1. Trigger prediction (also logs to SQLite monitor)
    req = urllib.request.Request(
        f"{API_URL}/predict",
        data=json.dumps({"ticker": "TCS.NS", "period": "2y"}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        prediction = json.loads(r.read())

    # 2. Check drift
    with urllib.request.urlopen(f"{API_URL}/drift", timeout=30) as r:
        drift = json.loads(r.read())

    if drift.get("psi", 0) > 0.2:
        print(f"ALERT: Drift PSI={drift['psi']} — retrain needed!")
    else:
        print(f"OK | Direction={prediction.get('ensemble_direction')} "
              f"| PSI={drift.get('psi')} | Price={prediction.get('last_price')}")

    return {"statusCode": 200, "body": json.dumps({
        "prediction": prediction, "drift": drift
    })}
