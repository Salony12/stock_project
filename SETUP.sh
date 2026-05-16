#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  COMPLETE SETUP SCRIPT FOR stock-prediction deployment
#  Run section by section — do NOT run the whole file at once
# ─────────────────────────────────────────────────────────────

# ══ SECTION 1: LOCAL SETUP ═══════════════════════════════════
# Run these in your terminal inside the stock-deploy folder

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train models and check everything works
python src/pipeline.py             # trains ARIMA+GARCH+RF+LSTM, saves to models/
mlflow ui                          # open http://localhost:5000 to see metrics

# Setup DVC for model versioning
dvc init
dvc add models/
git add models.dvc .gitignore
git commit -m "track: DVC model versioning"
dvc remote add -d s3remote s3://YOUR-BUCKET-NAME/dvc-store
dvc push                           # uploads models to S3

# Run tests
pytest tests/ -v

# Test API locally
uvicorn api.app:app --reload       # http://localhost:8000/docs


# ══ SECTION 2: GITHUB ════════════════════════════════════════
git init
git add .
git commit -m "feat: TCS stock prediction MLOps deployment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/stock-mlops.git
git push -u origin main

# Add these 2 secrets in GitHub → Settings → Secrets → Actions:
#   AWS_ACCESS_KEY_ID
#   AWS_SECRET_ACCESS_KEY


# ══ SECTION 3: AWS ONE-TIME SETUP ════════════════════════════
# Run ONCE after: aws configure

export AWS_REGION="us-east-1"
export REPO_NAME="stock-prediction"
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
export ECR_URI="$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$REPO_NAME"

# Create ECR repo
aws ecr create-repository --repository-name $REPO_NAME --region $AWS_REGION

# Build and push initial Docker image
aws ecr get-login-password --region $AWS_REGION | \
    docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"
docker build -t $REPO_NAME .
docker tag $REPO_NAME:latest $ECR_URI:latest
docker push $ECR_URI:latest

# Create ECS cluster
aws ecs create-cluster --cluster-name stock-cluster --region $AWS_REGION

# Register task definition (replace SUBNET_ID and SG_ID with yours from AWS console)
aws ecs register-task-definition \
    --family stock-prediction \
    --requires-compatibilities FARGATE \
    --network-mode awsvpc \
    --cpu 1024 --memory 2048 \
    --execution-role-arn "arn:aws:iam::$ACCOUNT_ID:role/ecsTaskExecutionRole" \
    --container-definitions "[{
        \"name\": \"stock-prediction\",
        \"image\": \"$ECR_URI:latest\",
        \"portMappings\": [{\"containerPort\": 8000}],
        \"essential\": true,
        \"environment\": [
            {\"name\": \"TICKER\", \"value\": \"TCS.NS\"},
            {\"name\": \"PERIOD\", \"value\": \"2y\"}
        ],
        \"logConfiguration\": {
            \"logDriver\": \"awslogs\",
            \"options\": {
                \"awslogs-group\": \"/ecs/stock-prediction\",
                \"awslogs-region\": \"$AWS_REGION\",
                \"awslogs-stream-prefix\": \"ecs\"
            }
        }
    }]"

# Create ECS service — REPLACE SUBNET_ID and SG_ID
aws ecs create-service \
    --cluster stock-cluster \
    --service-name stock-service \
    --task-definition stock-prediction \
    --desired-count 1 \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={
        subnets=[SUBNET_ID],
        securityGroups=[SG_ID],
        assignPublicIp=ENABLED}"

echo "ECS running! Get your public IP:"
echo "aws ecs list-tasks --cluster stock-cluster"


# ══ SECTION 4: KUBERNETES (optional, instead of ECS) ══════════
# Replace image URL in k8s/deployment.yaml first, then:

aws eks update-kubeconfig --name stock-cluster --region us-east-1
kubectl apply -f k8s/deployment.yaml
kubectl get pods           # wait for Running
kubectl get svc            # copy EXTERNAL-IP for Lambda


# ══ SECTION 5: LAMBDA (daily trigger) ════════════════════════
cd lambda && zip handler.zip handler.py

aws lambda create-function \
    --function-name stock-daily-trigger \
    --runtime python3.11 \
    --handler handler.lambda_handler \
    --zip-file fileb://handler.zip \
    --role arn:aws:iam::$ACCOUNT_ID:role/lambda-role \
    --environment "Variables={API_URL=http://YOUR_ECS_PUBLIC_IP}" \
    --timeout 360 \
    --region $AWS_REGION

# Schedule daily at 6am UTC
aws events put-rule \
    --name stock-daily \
    --schedule-expression "cron(0 6 * * ? *)"

aws lambda add-permission \
    --function-name stock-daily-trigger \
    --statement-id EventBridgeInvoke \
    --action lambda:InvokeFunction \
    --principal events.amazonaws.com \
    --source-arn "arn:aws:events:$AWS_REGION:$ACCOUNT_ID:rule/stock-daily"

aws events put-targets \
    --rule stock-daily \
    --targets "Id=1,Arn=arn:aws:lambda:$AWS_REGION:$ACCOUNT_ID:function:stock-daily-trigger"

echo "Done! Lambda will trigger /predict every day at 6am UTC"
