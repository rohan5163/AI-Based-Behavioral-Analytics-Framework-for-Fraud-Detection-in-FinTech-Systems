import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from keras.layers import Input, SeparableConv1D, GlobalAveragePooling1D, Dense
from keras.models import Model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXN_FILE = os.path.join(BASE_DIR, "transaction_biometrics.csv")
TXN_MODEL_DIR = os.path.join(BASE_DIR, "transaction_models")
os.makedirs(TXN_MODEL_DIR, exist_ok=True)

FEATURE_COLS = [
    "typing_speed_wpm",
    "avg_key_hold_ms",
    "avg_key_interval_ms",
    "mouse_distance_px",
    "session_duration_s",
    "text_length"
]

TIME_STEPS = len(FEATURE_COLS)
EMBED_DIM = 32

def build_encoder():
    inp = Input(shape=(TIME_STEPS, 1))
    x = SeparableConv1D(32, 3, activation="relu")(inp)
    x = SeparableConv1D(64, 3, activation="relu")(x)
    x = GlobalAveragePooling1D()(x)
    out = Dense(EMBED_DIM, activation="relu")(x)
    return Model(inp, out)

def compute_stats(emb):
    mu = np.mean(emb, axis=0)
    cov = np.cov(emb, rowvar=False) + np.eye(emb.shape[1]) * 0.03
    return mu, np.linalg.inv(cov)

def train_owner(owner, df):
    d = df[df["owner"] == owner]

    if len(d) < 8:
        print(f"Skipping {owner}, insufficient samples")
        return

    X = d[FEATURE_COLS].values.astype(float)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).reshape(-1, TIME_STEPS, 1)

    enc = build_encoder()
    emb = enc.predict(Xs, verbose=0)

    mu, cov_inv = compute_stats(emb)
    dists = np.sqrt(np.sum((emb - mu) @ cov_inv * (emb - mu), axis=1))
    threshold = np.percentile(dists, 97)

    enc.save(os.path.join(TXN_MODEL_DIR, f"txn_encoder_{owner}.keras"))
    joblib.dump(scaler, os.path.join(TXN_MODEL_DIR, f"txn_scaler_{owner}.pkl"))
    joblib.dump({
        "mu": mu, "cov_inv": cov_inv, "threshold": threshold
    }, os.path.join(TXN_MODEL_DIR, f"txn_mahalanobis_{owner}.pkl"))

    joblib.dump({
        "mean": np.mean(X, axis=0),
        "std": np.std(X, axis=0) + 1e-6
    }, os.path.join(TXN_MODEL_DIR, f"txn_feature_stats_{owner}.pkl"))

    print(f"Trained transaction model for {owner}")

def train_global(df):
    X = df[FEATURE_COLS].values.astype(float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X).reshape(-1, TIME_STEPS, 1)

    enc = build_encoder()
    emb = enc.predict(Xs, verbose=0)

    mu, cov_inv = compute_stats(emb)
    dist = np.sqrt(np.sum((emb - mu) @ cov_inv * (emb - mu), axis=1))
    thr = np.percentile(dist, 98)

    joblib.dump({
        "mu": mu, "cov_inv": cov_inv, "threshold": thr
    }, os.path.join(TXN_MODEL_DIR, "txn_global_mahalanobis.pkl"))

def retrain_all():
    df = pd.read_csv(TXN_FILE)

    if "owner" not in df.columns:
        raise Exception("CSV missing 'owner'. Delete transaction_biometrics.csv and recollect data.")

    owners = df["owner"].unique()
    for o in owners:
        train_owner(o, df)

    train_global(df)

if __name__ == "__main__":
    retrain_all()
