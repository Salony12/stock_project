import sqlite3, json, datetime
import numpy as np

DB = "predictions.db"

def init_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY, ts TEXT, ticker TEXT,
        direction TEXT, rf_prob REAL, votes INTEGER, payload TEXT)""")
    con.commit(); con.close()

def log_prediction(forecast: dict):
    init_db()
    con = sqlite3.connect(DB)
    con.execute("INSERT INTO predictions VALUES(NULL,?,?,?,?,?,?)", (
        datetime.datetime.utcnow().isoformat(),
        forecast.get("ticker",""),
        forecast.get("ensemble_direction"),
        forecast.get("rf_prob_up"),
        forecast.get("votes"),
        json.dumps(forecast),
    ))
    con.commit(); con.close()

def psi(expected, actual, bins=10):
    breaks = np.percentile(expected, np.linspace(0, 100, bins+1))
    breaks[0] -= 1e-6; breaks[-1] += 1e-6
    e = np.histogram(expected, breaks)[0] / len(expected)
    a = np.histogram(actual,   breaks)[0] / len(actual)
    e = np.where(e==0, 1e-4, e); a = np.where(a==0, 1e-4, a)
    return float(np.sum((a - e) * np.log(a / e)))

def drift_report():
    try:
        con = sqlite3.connect(DB)
        rows = con.execute("SELECT rf_prob FROM predictions ORDER BY ts").fetchall()
        con.close()
    except Exception:
        return {"status": "no data yet"}
    probs = [r[0] for r in rows if r[0] is not None]
    if len(probs) < 20:
        return {"status": "collecting", "count": len(probs)}
    mid   = len(probs) // 2
    score = psi(np.array(probs[:mid]), np.array(probs[mid:]))
    return {
        "psi": round(score, 4),
        "n":   len(probs),
        "status": "ALERT retrain now" if score > 0.2
                  else "WARNING" if score > 0.1
                  else "OK"
    }
