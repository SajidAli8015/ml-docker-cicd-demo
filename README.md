
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/u/sajidali8015)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![CI/CD Pipeline](https://github.com/SajidAli8015/ml-docker-cicd-demo/actions/workflows/deploy.yml/badge.svg)](https://github.com/SajidAli8015/ml-docker-cicd-demo/actions/workflows/deploy.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# ml-docker-cicd-demo

> A production-style ML pipeline built to demonstrate Docker containerization, multi-service architecture, and automated CI/CD — designed as a DevOps/MLOps portfolio project.

---

## What This Project Demonstrates

The ML use case (customer churn prediction) is intentionally simple. The focus is the **DevOps/MLOps setup**:

- **Multi-container Docker setup** with docker-compose — two services wired together on a shared network
- Each service containerized independently with optimized `python:3.11-slim` images
- **ML model artifacts baked into the backend image** at build time — fully self-contained, no external model server
- **Automated CI/CD**: GitHub Actions tests → builds → pushes to Docker Hub
- **Two-job pipeline**: tests run on every PR; images push only on merge to `main`
- **SHA-tagged images** for full rollback capability (`:<git-sha>` alongside `:latest`)
- **Health checks and startup dependency management** (`depends_on: condition: service_healthy`)
- **Separate compose files** for development (`docker-compose.yml`) vs production (`docker-compose.prod.yml`)
- **Environment-based config** via `.env` files — secrets never committed to git

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│              Docker Network (churn-net)          │
│                                                  │
│  ┌─────────────────┐      ┌──────────────────┐  │
│  │   Streamlit      │─────▶│    FastAPI        │  │
│  │   Frontend       │      │    Backend        │  │
│  │   port 8501      │◀─────│    port 8000      │  │
│  └─────────────────┘      └────────┬─────────┘  │
│                                     │             │
│                            ┌────────▼─────────┐  │
│                            │  churn_model.pkl  │  │
│                            │  scaler.pkl       │  │
│                            │  (baked into      │  │
│                            │   backend image)  │  │
│                            └──────────────────┘  │
└─────────────────────────────────────────────────┘
```

**2 containers total. No external database or model server required.**

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| ML Model | scikit-learn RandomForest | Churn classification |
| Backend API | FastAPI + uvicorn | REST API, input validation, inference |
| Frontend UI | Streamlit | Interactive web UI |
| Containerization | Docker (python:3.11-slim) | Reproducible, portable services |
| Orchestration | Docker Compose | Multi-container networking & startup order |
| CI/CD | GitHub Actions | Automated test → build → push pipeline |
| Registry | Docker Hub | Pre-built image storage for production pull |

---

## Project Structure

```
ml-docker-cicd-demo/
├── data/
│   └── churn.csv                  # Synthetic dataset (committed — repo works out of box)
├── model/
│   ├── generate_data.py           # Generates synthetic churn.csv
│   ├── train.py                   # Trains model, saves artifacts
│   ├── requirements.txt           # Model training dependencies
│   └── artifacts/
│       └── .gitkeep               # Folder tracked by git; .pkl files are gitignored
├── backend/
│   ├── main.py                    # FastAPI prediction API
│   ├── requirements.txt           # Backend dependencies
│   ├── Dockerfile                 # Backend container definition
│   └── tests/
│       └── test_api.py            # pytest tests — run in CI before docker build
├── frontend/
│   ├── app.py                     # Streamlit UI
│   ├── requirements.txt           # Frontend dependencies
│   └── Dockerfile                 # Frontend container definition
├── scripts/
│   ├── setup.sh                   # Generate data + train model (run once before Docker build)
│   └── run_tests.sh               # Run pytest suite
├── .github/
│   └── workflows/
│       └── deploy.yml             # GitHub Actions CI/CD pipeline
├── docker-compose.yml             # Local development — builds images from source
├── docker-compose.prod.yml        # Production — pulls pre-built images from registry
├── .env.example                   # Committed template showing required env vars
├── .gitignore
└── README.md
```

---

## Running This Project

### Option A — Pull from Docker Hub *(no code or Python needed)*

> Best for: trying the app quickly, or sharing with someone
> who just wants to run it without touching any code.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed

```bash
# Step 1 — Download the production compose file (no need to clone the repo)
curl -O https://raw.githubusercontent.com/SajidAli8015/ml-docker-cicd-demo/main/docker-compose.prod.yml

# Step 2 — Pull images from Docker Hub and start both containers
docker compose -f docker-compose.prod.yml up -d

# Step 3 — Confirm both containers are running
docker compose -f docker-compose.prod.yml ps
```

Open your browser:

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |

```bash
# To stop
docker compose -f docker-compose.prod.yml down
```

---

### Option B — Build Locally from Source

> Best for: developers who want to explore the code, modify it,
> or understand how the full pipeline fits together.

**Prerequisites:**
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed
- [Python 3.11](https://www.python.org/downloads/) installed
- [Git](https://git-scm.com/) installed

```bash
# Step 1 — Clone the repository
git clone https://github.com/SajidAli8015/ml-docker-cicd-demo.git
cd ml-docker-cicd-demo

# Step 2 — Install backend dependencies (only needed to run tests locally)
pip install -r backend/requirements.txt

# Step 3 — Train the model
# Reads data/churn.csv and saves .pkl files to model/artifacts/
# These artifacts are baked into the backend Docker image at build time
bash scripts/setup.sh

# Step 4 — Build Docker images and start both containers
docker compose up --build -d

# Step 5 — Confirm both containers are healthy
docker compose ps
```

Open your browser:

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

```bash
# Useful commands while the app is running
docker compose logs -f           # stream live logs from all containers
docker compose logs backend      # logs from backend only
docker compose logs frontend     # logs from frontend only
docker compose restart frontend  # restart one service without rebuilding
docker compose down              # stop and remove all containers
```

---

## Environment Setup

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Purpose | When needed |
|---|---|---|
| `API_URL` | URL the frontend uses to reach the backend | Local dev only — docker-compose sets this automatically |
| `ENV` | Environment label (development / production) | Local dev only |
| `DOCKERHUB_USERNAME` | Your Docker Hub username | Only if pushing images manually from your machine |
| `DOCKERHUB_TOKEN` | Your Docker Hub access token | Only if pushing images manually from your machine |

> **Note:** `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` are only needed
> in `.env` if you want to push images manually from your local machine.
> For the automated CI/CD pipeline, these are stored as GitHub Actions
> Secrets (repo → Settings → Secrets and variables → Actions) —
> never in the `.env` file.

---

## CI/CD Pipeline

```
Push to main
    │
    ▼
[Job 1: Run Tests]
  - Train model using data/churn.csv (from repo)
  - Install backend deps + pytest
  - Run 5 API tests
    │
    │ (only if tests pass + branch is main)
    ▼
[Job 2: Build & Push to Docker Hub]
  - Re-train model (fresh artifacts)
  - Log in to Docker Hub
  - Build + push backend image  (:latest + :<git-sha>)
  - Build + push frontend image (:latest + :<git-sha>)
```

- Every push and PR triggers **Job 1** (tests) — fast feedback in ~2 minutes
- Only pushes to `main` trigger **Job 2** (build + push)
- The backend image has **fresh `.pkl` files baked in** on every build
- Images tagged with both `:latest` and `:<git-sha>` — enables precise rollbacks

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API info and version |
| GET | `/health` | Health check (used by Docker healthcheck) |
| POST | `/predict` | Submit customer features, get churn prediction |

**Example POST `/predict` request:**

```json
{
  "tenure": 2,
  "monthly_charges": 90.0,
  "total_charges": 180.0,
  "contract": 0,
  "support_calls": 8
}
```

`contract` encoding: `0` = Month-to-month, `1` = One year, `2` = Two year

**Example response:**

```json
{
  "churn": true,
  "churn_probability": 0.84,
  "risk_level": "High",
  "confidence": "84.0%"
}
```

Interactive API docs available at **http://localhost:8000/docs** when running locally.

---

## Retraining the Model

The model trains on `data/churn.csv`. The synthetic dataset committed
to this repo lets everything run out of the box. To retrain on real
or updated data:

**Step 1 — Replace the dataset**

Update `data/churn.csv` with your own data. The file must have
these exact column names:

| Column | Type | Description |
|---|---|---|
| `tenure` | integer | Months as a customer |
| `monthly_charges` | float | Monthly bill amount |
| `total_charges` | float | Total amount billed |
| `contract` | string | `Month-to-month`, `One year`, or `Two year` |
| `support_calls` | integer | Number of support calls made |
| `churn` | integer | `0` = stayed, `1` = churned |

**Step 2 — Run the training script**

```bash
bash scripts/setup.sh
```

This reads `data/churn.csv`, trains a new RandomForest model, and
saves updated artifacts to `model/artifacts/`. It prints accuracy
and a full classification report when complete.

**Step 3 — Rebuild the backend image**

```bash
docker compose up --build -d
```

The new `.pkl` files are baked into a fresh backend image.
Your updated model is now live at http://localhost:8000.

> **Tip:** If you push the updated `data/churn.csv` to GitHub,
> the CI/CD pipeline automatically retrains the model and pushes
> a new Docker image — no manual steps needed.

---

## Rolling Back a Deployment

```bash
# Pull a specific previously-built image by its git SHA
docker pull sajidali8015/ml-docker-cicd-demo-backend:<sha>
```

Update the image tag in `docker-compose.prod.yml` and restart:

```bash
docker compose -f docker-compose.prod.yml up -d
```

Find previous SHAs in **GitHub Actions run history** or **Docker Hub tags**.

---

## GitHub Actions Secrets Required

Go to: **GitHub repo → Settings → Secrets and variables → Actions → New repository secret**

| Secret | Where to get it |
|---|---|
| `DOCKERHUB_USERNAME` | Your Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub → Account Settings → Personal access tokens → Read & Write |

---

## License

MIT
