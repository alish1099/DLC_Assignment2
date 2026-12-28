# Assignment 2: Operation Night Shift

**Course:** Deep Learning in Cybersecurity (DLC), Weeks 3–4  
**Topics:** CNN for Phishing URLs (Week 3); LSTM for HDFS Log Anomalies (Week 4)  
**Weight:** 25 points

## Project Structure

```
├── Assignment2_full.ipynb     # Complete notebook (all 5 tasks in one file)
├── 01_urls_baseline.ipynb     # Task 1: EDA, domain split, TF-IDF baseline
├── 02_char_cnn.ipynb          # Task 2: Character-level CNN
├── 03_redteam.ipynb           # Task 3: Red team adversarial URLs
├── 04_hdfs_rnn.ipynb          # Task 4: LSTM for HDFS log anomalies
├── 05_handover.ipynb          # Task 5: predict.py demo, forecast, CISO brief
├── predict.py                 # Scoring tool for new URLs or log sequences
├── redteam_urls.csv           # Red team crafted URLs
├── requirements.txt           # Python dependencies
├── models/                    # Saved model checkpoints and configs
│   ├── char_cnn_best.pt
│   ├── lstm_best.pt
│   ├── char_vocab.json
│   ├── cnn_threshold.json
│   ├── event_vocab.json
│   ├── lstm_config.json
│   ├── lstm_threshold.json
│   ├── tfidf_lr_baseline.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── count_baseline.joblib
│   └── event2col.joblib
├── figs/                      # Saved figures
├── outputs/                   # Scored outputs
│   ├── redteam_scored.csv
│   └── test_blocks_scored.csv
└── data/                      # Datasets (not included, see below)
```

## Dataset Setup

### PhiUSIIL Phishing URL Dataset
- Fetched automatically via `ucimlrepo` package (`fetch_ucirepo(id=967)`)
- ~235,800 URLs with columns: URL, Domain, label

### HDFS_v1 (Loghub)
- Download from: https://github.com/logpai/loghub (HDFS section)
- Place in `data/` folder:
  - `Event_traces.csv`
  - `anomaly_label.csv`
  - `HDFS.log_templates.csv`

## How to Run

### Option 1: Google Colab (recommended)
1. Upload `Assignment2_full.ipynb` to Google Drive
2. Upload HDFS files to `MyDrive/DLC_Assignment2/data/`
3. Open notebook in Colab → Runtime → Run All

### Option 2: Local
```bash
pip install -r requirements.txt
jupyter notebook Assignment2_full.ipynb
```

## predict.py Usage

```bash
# Score URLs
python predict.py input_urls.csv output.csv

# Score HDFS log sequences
python predict.py input_logs.csv output.csv
```

Input CSV must have either a `url` column or an `events` column.  
Output adds `score` (0–1) and `alert` (0 or 1).

## Environment

- Python 3.10+
- PyTorch, scikit-learn, pandas, matplotlib
- All models train on CPU in ~10–20 minutes
- Random seed: 42
