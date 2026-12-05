# UNSW-NB15 Dataset Download Instructions

## Official Source
The UNSW-NB15 dataset is available from the official website:
https://research.unsw.edu.au/projects/unsw-nb15-dataset

## Direct Download Links

### Option 1: CSV Files (Recommended for this project)
1. Training set: https://cloudstor.aarnet.edu.au/plus/index.php/s/2DhnLGDdEECo4ys/download?path=%2FUNSW-NB15%20-%20CSV%20Files&files=UNSW-NB15_1.csv
2. Additional partitions: UNSW-NB15_2.csv, UNSW-NB15_3.csv, UNSW-NB15_4.csv
3. Features description: https://cloudstor.aarnet.edu.au/plus/index.php/s/2DhnLGDdEECo4ys/download?path=%2F&files=NUSW-NB15_features.csv

### Option 2: Pre-split Training/Testing
- Training set: UNSW_NB15_training-set.csv
- Testing set: UNSW_NB15_testing-set.csv

## What to Download for This Project
Download **UNSW_NB15_training-set.csv** and **UNSW_NB15_testing-set.csv**

Place them in the `data/` folder.

## Dataset Details
- **Records**: ~257,673 total (175,341 training + 82,332 testing)
- **Features**: 49 columns including:
  - Basic flow features (duration, protocol, service)
  - IP addresses (source, destination)
  - Packet statistics (size, count, rate)
  - TCP flags
  - Attack labels (0 = normal, 1 = attack)
  - Attack categories (Fuzzers, Analysis, Backdoors, DoS, Exploits, Generic, Reconnaissance, Shellcode, Worms)

## Steps to Download
1. Visit: https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Scroll to "Download" section
3. Download the CSV files
4. Extract and place in `ANOMALYNET/data/` folder

## Alternative: Kaggle
The dataset is also available on Kaggle:
https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15

You can use the Kaggle CLI:
```bash
kaggle datasets download -d mrwellsdavid/unsw-nb15
```

---
**Note**: The dataset files are large (~500MB total) and are excluded from git via .gitignore
