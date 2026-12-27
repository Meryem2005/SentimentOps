
# SentimentOps — Intelligent Sentiment Analysis & MLOps Platform

![CI](https://github.com/Meryem2005/SentimentOps/actions/workflows/ci.yml/badge.svg)

**SentimentOps** is a full-stack Machine Learning and MLOps platform designed to analyze textual reviews and automatically classify their sentiment as positive or negative.

The platform combines a trained Machine Learning model, a REST API, a modern web interface, persistent data storage, automated testing, containerization, and continuous integration.

The project demonstrates the complete workflow of taking a Machine Learning model from experimentation to an operational application.

---

## 1. Project Objectives

The main objectives of SentimentOps are:

- Develop and evaluate a sentiment classification model.
- Expose Machine Learning predictions through a REST API.
- Build an interactive web application.
- Store prediction results in PostgreSQL.
- Monitor application and model performance.
- Containerize the application using Docker.
- Automate testing and code quality analysis.
- Apply DevOps and MLOps practices through CI/CD.

---

## 2. System Architecture

SentimentOps follows a modular architecture composed of three main services.

| Component | Technologies | Responsibility |
|---|---|---|
| Frontend | React, TypeScript, Vite | User interface |
| Backend | Python, FastAPI | REST API and prediction processing |
| Database | PostgreSQL 16 | Persistent prediction storage |
| Reverse Proxy | Nginx | Frontend serving and API proxying |
| ML Model | Scikit-learn | Sentiment classification |

### Architecture Diagram

```mermaid
flowchart TD
    U[User] --> F[React + TypeScript Frontend]
    F --> N[Nginx]
    N --> API[FastAPI Backend]
    API --> ML[TF-IDF + Logistic Regression]
    API --> DB[(PostgreSQL 16)]
    API --> MON[Monitoring and Statistics]
```

The services are orchestrated using Docker Compose.

---

## 3. Machine Learning Model

### Dataset

The model is trained and evaluated using the IMDb movie reviews dataset.

The task is a binary text classification problem:

- Positive sentiment
- Negative sentiment

### Model Pipeline

The implemented pipeline combines:

1. **TF-IDF:** transforms textual reviews into numerical feature vectors.
2. **Logistic Regression:** performs binary sentiment classification.
3. **Prediction confidence:** provides a confidence score with each prediction.

### Experimental Results

| Metric | Result |
|---|---:|
| Training samples | 24,904 |
| Testing samples | 24,801 |
| Accuracy | 88.35% |
| Precision | 88.15% |
| Recall | 88.71% |
| F1-score | 88.43% |
| Average benchmark latency | 0.2746 ms |
| Model version | 1.0.0 |

The benchmark latency represents the model benchmark measurement, not the complete HTTP request duration.

---

## 4. Application Features

SentimentOps provides five main application sections.

### 4.1 Overview
Displays the main application dashboard and key statistics.

### 4.2 Sentiment Analysis
Allows users to:
- Enter a textual review.
- Submit it for analysis.
- Obtain a positive or negative prediction.
- View the prediction confidence.
- See the model version and request duration.

### 4.3 Prediction History
Provides access to previously submitted predictions.

Features include:
- Prediction history.
- Search and filtering.
- Pagination.
- Sorting.
- CSV export.

### 4.4 Model Monitoring
Displays monitoring information and model-related performance indicators.

### 4.5 Settings
Provides access to application settings.

---

## 5. Technologies

### Machine Learning
- Python
- Scikit-learn
- TF-IDF
- Logistic Regression
- Joblib

### Backend
- FastAPI
- Uvicorn
- SQLAlchemy
- Psycopg

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS
- Nginx

### Database and DevOps
- PostgreSQL 16
- Docker
- Docker Compose
- Git
- GitHub
- GitHub Actions
- SonarCloud
- Pytest
- Vitest

---

## 6. Installation and Execution

### Prerequisites

Install the following tools:

- Git
- Docker Desktop
- Docker Compose

### Clone the Repository

```bash
git clone https://github.com/Meryem2005/SentimentOps.git
cd SentimentOps
```

### Environment Configuration

Create a `.env` file in the project root and configure the database variables according to the project's Docker Compose configuration.

Example:

```env
POSTGRES_DB=sentimentops
POSTGRES_USER=sentimentops_user
POSTGRES_PASSWORD=change_this_password
POSTGRES_PORT=5433
```

Replace the example password with a secure value.

**Security note:** Never publish your `.env` file or database credentials on GitHub.

### Build and Start the Application

```bash
docker compose build
docker compose up -d
```

### Verify the Containers

```bash
docker compose ps
```

The main services are:

- `db`
- `backend`
- `frontend`

The database should report a healthy status.

### Access the Application

| Component | URL |
|---|---|
| Web Application | http://localhost:8081 |
| FastAPI | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

---

## 7. REST API

The backend exposes REST endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API root |
| GET | `/health` | Application, model and database health |
| POST | `/predict` | Analyze a review |
| GET | `/stats` | Retrieve prediction statistics |
| GET | `/history` | Retrieve prediction history |
| GET | `/history/export` | Export prediction history as CSV |
| GET | `/monitoring` | Retrieve monitoring information |

The `/history` endpoint supports search, filtering, pagination and sorting.

Interactive API documentation is available at:

http://localhost:8000/docs

---

## 8. Testing and Code Quality

Automated tests are integrated into the project to validate the application.

### Backend Testing

The backend uses:

- Pytest
- Pytest-cov
- API and application logic tests

**Latest validated result:** 13 backend tests passed.

### Frontend Testing

The frontend uses:

- Vitest
- React Testing Library
- Coverage reporting

**Latest validated result:** 12 frontend tests passed.

### Code Quality with SonarCloud

SonarCloud is used for static code analysis and quality monitoring.

Latest validated analysis:

| Indicator | Result |
|---|---|
| Quality Gate | Passed |
| Overall coverage | 69.5% |
| Duplications | 2.1% |
| Security rating | A |
| Reliability rating | A |
| Maintainability rating | A |
| Security issues | 0 |
| Reliability issues | 0 |
| Maintainability issues | 0 |
| Security hotspots | 0 |

The overall coverage value is distinct from the coverage of new code evaluated by the Quality Gate.

---

## 9. Continuous Integration and CI/CD

GitHub Actions automates the project's validation workflow.

The workflow includes:

1. Checking out the source code.
2. Installing project dependencies.
3. Running backend tests.
4. Running frontend tests.
5. Generating coverage reports.
6. Performing code quality analysis with SonarCloud.

### Project Links

- [GitHub Repository](https://github.com/Meryem2005/SentimentOps)
- [GitHub Actions Workflows](https://github.com/Meryem2005/SentimentOps/actions)
- [SonarCloud Analysis](https://sonarcloud.io/project/overview?id=Meryem2005_SentimentOps)

---

## 10. Project Structure

```text
SentimentOps/
│
├── .github/
│   └── workflows/
│
├── backend/
│   ├── app/
│   ├── tests/
│   ├── Dockerfile
│   ├── init_db.py
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
│
├── ml/
│   ├── artifacts/
│   ├── data/
│   ├── evaluation/
│   └── training/
│
├── docker-compose.yml
├── sonar-project.properties
└── README.md
```

---

## 11. Stopping the Application

Stop the running containers:

```bash
docker compose stop
```

Restart them:

```bash
docker compose start
```

Stop and remove the containers:

```bash
docker compose down
```

The PostgreSQL volume is preserved unless the `-v` option is used.

---

## 12. Academic Context

**Project:** SentimentOps — Intelligent Sentiment Analysis & MLOps Platform

Developed as part of the engineering curriculum in Artificial Intelligence at **ENIAD de Berkane**.

**GitHub:** [Meryem2005](https://github.com/Meryem2005)

---

*SentimentOps — From Machine Learning to Production with DevOps & MLOps.*
