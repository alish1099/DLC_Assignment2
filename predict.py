"""
predict.py — Score new URLs or HDFS log sequences with trained models.

Usage:
    python predict.py input.csv output.csv

The input CSV must have either a 'url' column or an 'events' column.
- url:    raw URL string
- events: space-separated event IDs (e.g. "E5 E22 E5 E11 E9")

Output: same rows with two new columns: score (0–1) and alert (0 or 1).
"""

import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# ── Model definitions ──────────────────────────────────────────────────────

class CharCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, num_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(embed_dim, num_filters, kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = x.permute(0, 2, 1)
        x = self.conv1d(x)
        x = self.relu(x)
        x = x.max(dim=2).values
        x = self.dropout(x)
        x = self.fc(x)
        return x.squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, num_events, embed_dim=16, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(num_events, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        x = self.embedding(x)
        lengths = lengths.clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        out = self.fc(h_n.squeeze(0))
        return out.squeeze(1)


# ── Scoring functions ──────────────────────────────────────────────────────

def score_urls(df, models_dir="models"):
    with open(f"{models_dir}/char_vocab.json") as f:
        char2idx = json.load(f)
    with open(f"{models_dir}/cnn_threshold.json") as f:
        config = json.load(f)

    vocab_size = config["vocab_size"]
    max_len = config["max_len"]
    threshold = config["threshold"]

    model = CharCNN(vocab_size)
    model.load_state_dict(torch.load(f"{models_dir}/char_cnn_best.pt", map_location="cpu", weights_only=True))
    model.eval()

    encoded = []
    for url in df["url"]:
        enc = [char2idx.get(c, 1) for c in str(url)[:max_len]]
        enc = enc + [0] * (max_len - len(enc))
        encoded.append(enc)

    X = torch.tensor(encoded, dtype=torch.long)
    with torch.no_grad():
        logits = model(X)
        probs = torch.sigmoid(logits).numpy()

    df["score"] = np.round(probs, 6)
    df["alert"] = (probs >= threshold).astype(int)
    return df


def score_logs(df, models_dir="models"):
    with open(f"{models_dir}/event_vocab.json") as f:
        event2idx = json.load(f)
    with open(f"{models_dir}/lstm_config.json") as f:
        config = json.load(f)
    with open(f"{models_dir}/lstm_threshold.json") as f:
        thresh_config = json.load(f)

    num_events = config["num_events"]
    max_seq_len = config["max_seq_len"]
    threshold = thresh_config["threshold"]

    model = LogLSTM(num_events)
    model.load_state_dict(torch.load(f"{models_dir}/lstm_best.pt", map_location="cpu", weights_only=True))
    model.eval()

    encoded, lengths = [], []
    for events_str in df["events"]:
        events = str(events_str).strip().split()
        enc = [event2idx.get(e, 1) for e in events[:max_seq_len]]
        length = len(enc)
        enc = enc + [0] * (max_seq_len - length)
        encoded.append(enc)
        lengths.append(length)

    X = torch.tensor(encoded, dtype=torch.long)
    L = torch.tensor(lengths, dtype=torch.long)
    with torch.no_grad():
        logits = model(X, L)
        probs = torch.sigmoid(logits).numpy()

    df["score"] = np.round(probs, 6)
    df["alert"] = (probs >= threshold).astype(int)
    return df


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 3:
        print("Usage: python predict.py input.csv output.csv")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    df = pd.read_csv(input_path)

    if "url" in df.columns:
        print(f"Detected URL input ({len(df)} rows). Scoring with CNN...")
        df = score_urls(df)
    elif "events" in df.columns:
        print(f"Detected log input ({len(df)} rows). Scoring with LSTM...")
        df = score_logs(df)
    else:
        print("Error: input CSV must have a 'url' or 'events' column.")
        sys.exit(1)

    df.to_csv(output_path, index=False)
    print(f"Output saved to {output_path}")
    print(f"\nFirst rows:")
    print(df.head(10).to_string(index=False))
    print(f"\nAlerts: {df['alert'].sum()}/{len(df)}")


if __name__ == "__main__":
    main()
