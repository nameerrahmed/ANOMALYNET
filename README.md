# ANOMALYNET
**Network Traffic Anomaly Detection Workbench**

A web-based platform for detecting anomalies in network traffic using machine learning.

## Features
- Upload network traffic datasets (CSV format)
- Train multiple anomaly detection models:
  - Isolation Forest
  - One-Class SVM
- Compare model performance
- View detected anomalies with confidence scores
- Evaluate models using precision, recall, F1-score, and confusion matrix

## Tech Stack
- **Backend**: Python, FastAPI, scikit-learn
- **Frontend**: React (or HTML/CSS/JavaScript)
- **Dataset**: UNSW-NB15
- **ML Models**: Isolation Forest, One-Class SVM

## Project Structure
```
ANOMALYNET/
├── backend/          # FastAPI server and ML logic
├── frontend/         # React web application
├── data/             # Network traffic datasets
├── models/           # Trained model files
└── docs/             # Documentation
```

## Installation

### Prerequisites
- Python 3.14+
- Node.js (for frontend)

### Setup
1. Clone the repository
2. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
(Coming soon)

## Team Members
- Member 1: Data preprocessing
- Member 2: ML models
- Member 3: Backend API
- Member 4: Frontend

## Dataset
Using UNSW-NB15 network traffic dataset with labeled normal and attack traffic.

---
🤖 Built for Computer Networks Course Project
