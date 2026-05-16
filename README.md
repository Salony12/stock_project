# Stock Prediction — MLOps Deployment
## TCS.NS | ARIMA + GARCH + Random Forest + LSTM Ensemble

---

## Open in VSCode
1. Unzip this folder
2. Open VSCode → File → Open Folder → select `stock-mlops-vscode`
3. Open the terminal (Ctrl+` ) and follow steps below

---

## Step 1 — Install (run once)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Step 2 — Train models
```bash
python src/pipeline.py
# Trains ARIMA + GARCH + RF + LSTM, saves to models/
# Opens MLflow at http://localhost:5000 after run
mlflow ui
```

## Step 3 — Run API locally
```bash
uvicorn api.app:app --reload
# Open http://localhost:8000/docs
```

## Step 4 — Run tests
```bash
pytest tests/ -v
```

## Step 5 — DVC (model versioning)
```bash
dvc init
dvc add models/
git add models.dvc .gitignore
git commit -m "track: dvc model versioning"
dvc remote add -d s3remote s3://YOUR-BUCKET/dvc-store
dvc push
```

## Step 6 — Push to GitHub
```bash
git init
git add .
git commit -m "feat: stock prediction MLOps"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/stock-mlops.git
git push -u origin main
```
Then add GitHub Secrets: `AWS_ACCESS_KEY_ID` + `AWS_SECRET_ACCESS_KEY`
(Repo → Settings → Secrets → Actions)

## Step 7 — AWS Setup (run SETUP.sh section by section)
```bash
aws configure     # enter your AWS keys
bash SETUP.sh     # read and run each section manually
```

## Step 8 — Kubernetes
```bash
# Edit k8s/deployment.yaml — replace YOUR_ACCOUNT_ID
aws eks update-kubeconfig --name stock-cluster --region us-east-1
kubectl apply -f k8s/deployment.yaml
kubectl get svc   # copy EXTERNAL-IP
```

## Step 9 — Lambda
```bash
# Edit lambda/handler.py — set API_URL to your ECS or K8s IP
# Then run Section 5 of SETUP.sh
```

---

## Project Structure
```
stock-mlops-vscode/
├── src/
│   ├── pipeline.py      ← all ML logic (ARIMA+GARCH+RF+LSTM)
│   └── monitor.py       ← drift detection (PSI)
├── api/
│   └── app.py           ← FastAPI (/predict /health /drift)
├── tests/
│   └── test_pipeline.py ← pytest suite
├── lambda/
│   └── handler.py       ← daily AWS Lambda trigger
├── k8s/
│   └── deployment.yaml  ← Kubernetes deploy + service
├── models/              ← saved models (tracked by DVC)
├── .github/workflows/
│   └── ci-cd.yml        ← GitHub Actions → ECR → ECS
├── .vscode/
│   ├── settings.json    ← Python interpreter + test config
│   └── launch.json      ← Run/debug configs
├── Dockerfile
├── requirements.txt
├── SETUP.sh             ← all commands in one place
└── .gitignore
```

## API Endpoints
| Method | URL | Description |
|--------|-----|-------------|
| GET  | /health  | Health check |
| POST | /predict | Run ensemble forecast |
| GET  | /drift   | PSI drift score |

## Environment Variables
| Variable | Default | Change in |
|----------|---------|-----------|
| TICKER   | TCS.NS  | .vscode/settings.json |
| PERIOD   | 2y      | .vscode/settings.json |
| TEST_SIZE| 60      | src/pipeline.py Config class |
| SEQ_LEN  | 20      | src/pipeline.py Config class |
# stock_project
