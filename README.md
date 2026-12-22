# ANOMALYNET
**Network Traffic Anomaly Detection Workbench**

A web-based platform for detecting anomalies in network traffic using machine learning.

## Wireshark captures and live monitoring

- Install Wireshark with TShark and Npcap (Windows). The app finds TShark on PATH or under the standard Wireshark installation folder.
- Open **Scan traffic** to upload CSV, PCAP, PCAPNG or CAP files up to 64 MiB. Captures are summarized into bidirectional IPv4/IPv6 flows with packet counts, IP bytes, duration and rates. Source/destination endpoints and the first packet number are kept for review.
- A separate capture or CSV can supply normal reference traffic. Random Forest and Gradient Boosting require labeled reference flows. The bundled UNSW-NB15 reference uses a reduced set of comparable features when scanning packets, so results differ from the CSV benchmark.
- For labeled evaluation, download the extracted flows, prepare a CSV with each flow's `first_packet` and its verified `label` (0 or 1), then upload the capture and its label CSV together.
- Open **Live monitor**, find interfaces, select an interface and a pretrained model, and start. It reads successive 10-second capture windows and displays alerts after analysis. Keep the page open.
- If the saved model bundle is missing, run `.\venv\Scripts\python.exe -X utf8 backend/pretrain_live.py` once with the official UNSW-NB15 files in `data/`. The script saves the models and their fitted preprocessing, chooses thresholds using a validation split, and reports results on the official test file. The live monitor loads the resulting bundle before capturing.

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

1. **Clone the repository**
   ```bash
   git clone https://github.com/nameerahmed2005-spec/ANOMALYNET.git
   cd ANOMALYNET
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Dataset Setup** ⚠️ **Important**
   
   The UNSW-NB15 dataset files are **not included** in this repository due to their size (~47MB total).
   
   **Option 1: Download Real Dataset**
   - Download from [UNSW-NB15 official source](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
   - Place these files in the `data/` folder:
     - `UNSW_NB15_training-set.csv`
     - `UNSW_NB15_testing-set.csv`
   - See `data/DOWNLOAD_INSTRUCTIONS.md` for detailed steps
   
   **Option 2: Generate Sample Dataset** (for quick testing)
   ```bash
   cd data
   python generate_sample_data.py
   ```
   This creates a smaller `sample_network_traffic.csv` with 5,000 records.

## Usage

### Starting the Backend API

1. Navigate to backend folder:
   ```bash
   cd backend
   ```

2. Start the FastAPI server:
   ```bash
   python main.py
   ```

3. API will be available at:
   - **API Root**: http://localhost:8000
   - **Interactive Docs**: http://localhost:8000/docs
   - **API Status**: http://localhost:8000/api/status

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API health check |
| `/api/status` | GET | Check dataset/model status |
| `/api/upload` | POST | Upload network traffic CSV |
| `/api/train` | POST | Train anomaly detection model |
| `/api/predict` | POST | Detect anomalies |
| `/api/results` | GET | Get training metrics |
| `/api/models` | GET | List trained models |

### Testing the API

Visit http://localhost:8000/docs for interactive API testing with Swagger UI.

## Team Members
- Member 1: Data preprocessing
- Member 2: ML models
- Member 3: Backend API
- Member 4: Frontend

## Dataset
Using UNSW-NB15 network traffic dataset with labeled normal and attack traffic.

---
🤖 Built for Computer Networks Course Project
