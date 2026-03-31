# 🛡️ Behaviour-Based Insider Threat Detection System

An unsupervised machine learning system that detects potential insider threats by analysing user login patterns and file access behaviour using **Isolation Forest** anomaly detection.

![Threat Detection Results](threat_detection_results.png)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Pipeline Steps](#pipeline-steps)
- [Output Explanation](#output-explanation)
- [Technologies Used](#technologies-used)

---

## Overview

Insider threats — malicious activities by authorised users — are among the hardest security risks to detect. This project builds a **behaviour-based detection system** that:

1. Generates realistic synthetic user activity logs
2. Engineers behavioural features from login and file-access data
3. Profiles normal vs. abnormal user behaviour
4. Applies **Isolation Forest** (unsupervised ML) to flag anomalous users
5. Visualises results with annotated scatter plots

The system operates **without labelled data**, making it suitable for real-world scenarios where insider activity is rare and unlabelled.

---

## Features

- ✅ Synthetic dataset generation with controllable suspicious behaviour
- ✅ Automated data loading with missing-value checks
- ✅ DateTime preprocessing with hour/day extraction
- ✅ 7 engineered behavioural features per user
- ✅ StandardScaler normalisation for fair comparison
- ✅ Isolation Forest anomaly detection
- ✅ Detailed console output with step-by-step results
- ✅ Scatter plot visualisation with anomaly highlighting
- ✅ Plain-English output explanation

---

## Project Structure

```
Insider-Threat-Detection/
│
├── generate_data.py                 # Step 1: Synthetic dataset generator
├── insider_threat_detection.py      # Steps 2–10: Full detection pipeline
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
├── README.md                        # This file
│
├── logon_sample.csv                 # Generated: Login/logoff records
├── file_sample.csv                  # Generated: File access records
└── threat_detection_results.png     # Generated: Visualisation output
```

---

## Setup & Installation

### Prerequisites

- **Python 3.8+** installed on your system
- **pip** package manager

### Step 1: Clone the Repository

```bash
git clone https://github.com/SaukhyadMohole/Insider-Threat-Detection.git
cd Insider-Threat-Detection
```

### Step 2: (Optional) Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the complete pipeline with a **single command**:

```bash
python insider_threat_detection.py
```

This will:
1. Auto-generate the CSV datasets (if they don't exist)
2. Run all 10 pipeline steps
3. Print results to the console
4. Save the visualisation plot as `threat_detection_results.png`

> **Note:** To regenerate the datasets from scratch, delete the existing CSV files and re-run.

---

## Pipeline Steps

### Step 1 — Dataset Generation (`generate_data.py`)

Generates two CSV files with realistic synthetic data:

| File | Columns | Records |
|------|---------|---------|
| `logon_sample.csv` | id, date, user, pc, activity | ~2,260 |
| `file_sample.csv` | id, date, user, pc, filename, activity | ~3,100 |

- **20 users** across **15 workstations** over **30 days**
- **4 suspicious users** exhibit late-night logins and excessive file copying
- **16 normal users** show standard daytime working patterns

### Step 2 — Load Data

Loads both CSVs into pandas DataFrames, displays sample rows, and checks for missing values.

### Step 3 — Data Preprocessing

- Converts `date` strings to `datetime` objects
- Extracts `hour` (0–23) and `day` columns
- Sorts records by user and timestamp

### Step 4 — Feature Engineering

Creates **7 behavioural features** per user:

| Feature | Description |
|---------|-------------|
| `login_count` | Total number of logins |
| `avg_login_hour` | Average login hour (24-hr format) |
| `after_hours_logins` | Logins before 6 AM or after 8 PM |
| `after_hours_ratio` | Fraction of after-hours logins |
| `file_access_count` | Total file operations |
| `file_copy_count` | Number of file copy actions |
| `copy_ratio` | Proportion of copies vs. total file ops |

### Step 5 — Behaviour Profiling

Normalises all features using `StandardScaler` (zero mean, unit variance) to ensure no single feature dominates based on scale.

### Step 6 — Anomaly Detection

Trains an **Isolation Forest** model:

- **Algorithm**: Randomly partitions data; anomalies are isolated in fewer splits
- **Parameters**: `n_estimators=200`, `contamination=0.15`
- **Output**:
  - `anomaly_label`: `-1` (anomaly) or `1` (normal)
  - `anomaly_score`: Lower score = more anomalous

### Step 7 — Results Output

Prints detected anomalous users with all feature values and a full ranked table.

### Step 8 — Visualisation

Generates a dual scatter plot:
1. **Login Count vs File Access Count**
2. **After-Hours Ratio vs Copy Ratio**

Anomalies are marked with red ✕ markers; normal users with teal circles. User labels annotate flagged points.

### Steps 9–10 — Code Quality & Explanation

- Modular function-based architecture
- Comprehensive comments
- Plain-English output explanation of the detection logic and results

---

## Output Explanation

### Sample Detection Results

```
DETECTED ANOMALOUS / SUSPICIOUS USERS:
  user003  |  logins: 112  |  after-hrs ratio: 0.61  |  copies: 256  |  score: -0.048
  user007  |  logins: 107  |  after-hrs ratio: 0.64  |  copies: 267  |  score: -0.028
  user012  |  logins: 105  |  after-hrs ratio: 0.56  |  copies: 239  |  score: -0.022
```

### Normal vs. Suspicious Comparison

| Metric | Normal Users | Suspicious Users |
|--------|-------------|-----------------|
| Logins/month | 40–50 | 100–112 |
| After-hours ratio | 0% | 56–64% |
| File copies | 5–14 | 239–267 |
| Copy ratio | 6–16% | 60–68% |
| Anomaly score | +0.08 to +0.23 | -0.05 to -0.02 |

### How to Interpret

- **`anomaly_label = -1`** → Flagged as a potential insider threat
- **`anomaly_label = 1`** → Normal behaviour
- **`anomaly_score`** → Lower (more negative) = more anomalous
- Flagged users typically show: excessive logins, late-night access, and high file copy rates

---

## Technologies Used

| Library | Purpose |
|---------|---------|
| **pandas** | Data loading, manipulation, and feature aggregation |
| **numpy** | Numerical operations |
| **scikit-learn** | Isolation Forest model and StandardScaler |
| **matplotlib** | Scatter plot visualisation |

---

## License

This project is for academic / educational purposes.
