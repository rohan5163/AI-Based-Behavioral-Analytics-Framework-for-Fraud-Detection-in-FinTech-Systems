# try_final.py
# AI-POWERED BEHAVIOURAL BIOMETRICS FOR FRAUD DETECTION
# Credit Card (RF+PCA), PaySim (LSTM), HMOG (1D-CNN) + XAI

import os
import argparse
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve
)
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import (
#     Dense, LSTM, Dropout, Conv1D, GlobalMaxPooling1D, BatchNormalization
# )

from keras.models import Sequential
from keras.layers import (
    Dense, LSTM, Dropout, Conv1D, GlobalMaxPooling1D, BatchNormalization
)

# -------------------------------------------------------------------------
# GLOBAL PLOTTING STYLE
# -------------------------------------------------------------------------
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (7, 5)


# -------------------------------------------------------------------------
# SEEDING & GPU CONFIG
# -------------------------------------------------------------------------
def set_seeds(seed: int = 42):
    """Set seeds for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)


def configure_tf_gpu(force_cpu: bool = False, gpu_device_id: int = 0) -> str:
    """
    Configure TensorFlow to use a specific GPU if available.
    Returns "cpu" or "gpu:<id>".

    NOTE:
      - Task Manager's GPU 0 / 1 labels are NOT the same as TensorFlow indices.
      - Your RTX 2050 will normally appear as TensorFlow GPU index 0.
    """
    print("TensorFlow version:", tf.__version__)

    if force_cpu:
        print("GPU usage disabled via --force_cpu. Forcing CPU only.")
        tf.config.set_visible_devices([], "GPU")
        return "cpu"

    try:
        physical_gpus = tf.config.list_physical_devices("GPU")
        print("Physical GPUs visible to TensorFlow:", physical_gpus)

        if not physical_gpus:
            print("No GPU detected by TensorFlow; using CPU.")
            return "cpu"

        gpu_index = min(max(gpu_device_id, 0), len(physical_gpus) - 1)
        chosen_gpu = physical_gpus[gpu_index]

        tf.config.set_visible_devices(chosen_gpu, "GPU")
        tf.config.experimental.set_memory_growth(chosen_gpu, True)

        logical_gpus = tf.config.list_logical_devices("GPU")
        print(f"Using GPU device index {gpu_index}: {chosen_gpu}")
        print("Logical GPUs:", logical_gpus)
        return f"gpu:{gpu_index}"
    except Exception as e:
        print("Could not configure GPUs, falling back to CPU. Error:", e)
        return "cpu"


# -------------------------------------------------------------------------
# DATASET LOADING HELPERS
# -------------------------------------------------------------------------
def ensure_csv_exists(path: str, name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{name} CSV not found at path:\n  {path}\n"
            f"Please check:\n"
            f"  - Folder name spelling (e.g., 'fraudetection' vs 'fraudection')\n"
            f"  - Correct base directory (e.g., C:\\projects\\fraudetection)\n"
            f"  - Exact file name (creditcard.csv vs credit_card.csv, etc.)"
        )


def load_datasets(base_dir: str,
                  credit_name: str,
                  paysim_name: str,
                  hmog_name: str):
    credit_path = os.path.join(base_dir, credit_name)
    paysim_path = os.path.join(base_dir, paysim_name)
    hmog_path = os.path.join(base_dir, hmog_name)

    print("Resolved paths:")
    print("  Credit card CSV:", credit_path)
    print("  PaySim CSV     :", paysim_path)
    print("  HMOG CSV       :", hmog_path)

    ensure_csv_exists(credit_path, "Credit card")
    ensure_csv_exists(paysim_path, "PaySim")
    ensure_csv_exists(hmog_path, "HMOG")

    print("\nLoading CSVs...")
    credit_df = pd.read_csv(credit_path)
    paysim_df = pd.read_csv(paysim_path)
    hmog_df = pd.read_csv(hmog_path)

    print("  Credit card shape:", credit_df.shape)
    print("  PaySim shape      :", paysim_df.shape)
    print("  HMOG shape        :", hmog_df.shape)

    return credit_df, paysim_df, hmog_df


# -------------------------------------------------------------------------
# METRICS & PLOTS
# -------------------------------------------------------------------------
def plot_conf_mat(cm, labels, title="Confusion Matrix"):
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    # plt.show()
    plt.close()


def plot_roc(y_true, y_scores, title="ROC Curve"):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    # plt.show()
    plt.close()


def print_metrics(y_true, y_pred):
    print(classification_report(y_true, y_pred, digits=4))


def evaluate_binary_clf(y_true, y_pred, y_score, name="Model"):
    print(f"========== {name} ==========")
    cm = confusion_matrix(y_true, y_pred)
    plot_conf_mat(cm, labels=["Normal", "Fraud"], title=f"{name} – Confusion Matrix")
    print_metrics(y_true, y_pred)
    if y_score is not None:
        auc = roc_auc_score(y_true, y_score)
        print(f"AUC-ROC: {auc:.4f}")
    print()


# -------------------------------------------------------------------------
# XAI HELPERS FOR HMOG CNN
# -------------------------------------------------------------------------
@tf.function
def grad_importance(model, inputs):
    """Gradient-based importance scores for each feature per sample."""
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        preds = model(inputs)
    grads = tape.gradient(preds, inputs)
    if grads is None:
        raise ValueError("Gradient computation returned None; "
                         "model output may not depend on inputs.")
    return tf.abs(grads)


def explain_hmog_cnn(model, X_batch, feature_names):
    """
    model: trained 1D-CNN
    X_batch: (batch, n_features, 1)
    feature_names: list of length n_features
    """
    X_tensor = tf.convert_to_tensor(X_batch, dtype=tf.float32)
    grads = grad_importance(model, X_tensor).numpy()   # (batch, n_features, 1)
    grads = grads.squeeze(-1)                          # (batch, n_features)

    global_importance = grads.mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": global_importance
    }).sort_values("importance", ascending=False)

    return importance_df, grads


def detect_fraud_hmog_xai(new_behaviour_df, scaler, cnn_model, explainer,
                          numeric_cols_hm, threshold=0.5, top_k=3, debug=False):
    """
    XAI wrapper for HMOG: predictions + per-sample explanations.
    """
    missing_cols = set(numeric_cols_hm) - set(new_behaviour_df.columns)
    extra_cols = set(new_behaviour_df.columns) - set(numeric_cols_hm)

    if debug:
        print("Missing columns:", missing_cols)
        print("Extra columns:", extra_cols)

    if missing_cols:
        raise ValueError(f"New HMOG data is missing required columns: {missing_cols}")

    X_df = new_behaviour_df[numeric_cols_hm].copy()

    X_scaled = scaler.transform(X_df)
    n_samples, n_feats = X_scaled.shape
    X_cnn = X_scaled.reshape(n_samples, n_feats, 1)

    raw = cnn_model.predict(X_cnn)
    raw = np.asarray(raw)

    if raw.ndim == 1:
        probs = raw.ravel()
    elif raw.ndim == 2:
        if raw.shape[1] == 1:
            probs = raw.ravel()
        elif raw.shape[1] == 2:
            probs = raw[:, 1].ravel()
        else:
            probs = raw[:, 0].ravel()
    else:
        probs = raw.ravel()

    if probs.shape[0] != n_samples:
        raise ValueError(
            f"Model returned {probs.shape[0]} probabilities for {n_samples} samples."
        )

    preds = (probs >= threshold).astype(int)

    importance_df_global, grads = explainer(cnn_model, X_cnn, numeric_cols_hm)

    explanations = []
    for i in range(n_samples):
        grad_row = grads[i]
        top_idx = np.argsort(grad_row)[::-1][:top_k]
        top_feats = [(numeric_cols_hm[j], grad_row[j]) for j in top_idx]
        feat_str = ", ".join(
            f"{name} (importance={imp:.4f})" for (name, imp) in top_feats
        )
        if preds[i] == 1:
            explanation = f"Predicted FRAUD. Top contributing features: {feat_str}"
        else:
            explanation = f"Predicted NORMAL. Top contributing features: {feat_str}"
        explanations.append(explanation)

    result_df = new_behaviour_df.copy()
    result_df["fraud_probability"] = probs
    result_df["fraud_pred"] = preds
    result_df["explanation"] = explanations

    if debug:
        print("\nGlobal importance (top 10 features):")
        print(importance_df_global.head(10))

    return result_df, importance_df_global


# -------------------------------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()

    # IMPORTANT: change these defaults if your filenames differ
    parser.add_argument(
        "--data_dir",
        default=r"C:\projects\fraudetection",
        help="Base directory containing the CSV files"
    )
    parser.add_argument(
        "--credit_name",
        default="creditcard.csv.csv",   # change to "creditcard.csv" if needed
        help="File name of credit card dataset"
    )
    parser.add_argument(
        "--paysim_name",
        default="paysim.csv.csv",       # change to "paysim.csv" if needed
        help="File name of PaySim dataset"
    )
    parser.add_argument(
        "--hmog_name",
        default="hmogsample.csv.csv",   # change to "hmogsample.csv" if needed
        help="File name of HMOG dataset"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--force_cpu",
        action="store_true",
        help="Force CPU even if GPU is available"
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="TensorFlow GPU index to use (RTX 2050 will usually be 0)"
    )

    # PaySim memory-control params
    parser.add_argument(
        "--paysim_seq_len",
        type=int,
        default=30,
        help="Sequence length for PaySim LSTM"
    )
    parser.add_argument(
        "--paysim_stride",
        type=int,
        default=10,
        help="Stride when forming PaySim sequences (larger = fewer sequences)"
    )
    parser.add_argument(
        "--paysim_max_sequences",
        type=int,
        default=200000,
        help="Maximum number of PaySim sequences to keep (prevents RAM crash)"
    )

    args = parser.parse_args()

    # --- Seeds & GPU config ---
    set_seeds(args.seed)
    device_str = configure_tf_gpu(
        force_cpu=args.force_cpu,
        gpu_device_id=args.gpu_id
    )
    print(f"TensorFlow device in use: {device_str}")

    # --- Load datasets ---
    credit_df, paysim_df, hmog_df = load_datasets(
        base_dir=args.data_dir,
        credit_name=args.credit_name,
        paysim_name=args.paysim_name,
        hmog_name=args.hmog_name
    )

    # =========================================================
    # 1. CREDIT CARD – RF + PCA + SMOTE
    # =========================================================
    print("\n================ CREDIT CARD – RF+PCA ================")
    print(credit_df.head())
    print(credit_df["Class"].value_counts())

    X_cc = credit_df.drop(columns=["Class"])
    y_cc = credit_df["Class"].astype(int)

    X_train_cc, X_test_cc, y_train_cc, y_test_cc = train_test_split(
        X_cc, y_cc, test_size=0.2, random_state=args.seed, stratify=y_cc
    )

    print("Train shape:", X_train_cc.shape, "Test shape:", X_test_cc.shape)

    scaler_cc = StandardScaler()
    X_train_cc_scaled = scaler_cc.fit_transform(X_train_cc)
    X_test_cc_scaled = scaler_cc.transform(X_test_cc)

    pca_cc = PCA(n_components=0.95, random_state=args.seed)
    X_train_cc_pca = pca_cc.fit_transform(X_train_cc_scaled)
    X_test_cc_pca = pca_cc.transform(X_test_cc_scaled)

    print("PCA shape train:", X_train_cc_pca.shape, "PCA shape test:", X_test_cc_pca.shape)

    smote_cc = SMOTE(random_state=args.seed)
    X_train_cc_res, y_train_cc_res = smote_cc.fit_resample(X_train_cc_pca, y_train_cc)
    print("After SMOTE:", X_train_cc_res.shape, pd.Series(y_train_cc_res).value_counts())

    rf_cc = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=args.seed,
        n_jobs=1
    )
    rf_cc.fit(X_train_cc_res, y_train_cc_res)

    y_pred_cc = rf_cc.predict(X_test_cc_pca)
    y_proba_cc = rf_cc.predict_proba(X_test_cc_pca)[:, 1]

    evaluate_binary_clf(y_test_cc, y_pred_cc, y_proba_cc, name="CreditCard RF+PCA")
    _ = plot_roc(y_test_cc, y_proba_cc, title="CreditCard RF+PCA ROC")

    def detect_fraud_credit_card(new_tx_df, scaler, pca, model, threshold=0.5):
        assert set(new_tx_df.columns) == set(X_cc.columns), \
            "New transactions must have the same columns as training data."
        X_scaled = scaler.transform(new_tx_df)
        X_pca = pca.transform(X_scaled)
        proba = model.predict_proba(X_pca)[:, 1]
        pred = (proba >= threshold).astype(int)
        result = new_tx_df.copy()
        result["fraud_probability"] = proba
        result["fraud_pred"] = pred
        return result

    credit_sample = X_test_cc.iloc[:10].copy()
    credit_result_sample = detect_fraud_credit_card(
        credit_sample, scaler_cc, pca_cc, rf_cc, threshold=0.5
    )
    print("\nSample Credit Card Fraud Predictions:")
    print(credit_result_sample[["fraud_probability", "fraud_pred"]].head(10))

    # =========================================================
    # 2. PAYSIM – LSTM (MEMORY-SAFE VERSION)
    # =========================================================
    print("\n================ PAYSIM – LSTM ================")
    print(paysim_df.head())

    label_col_ps = "isFraud"
    if label_col_ps not in paysim_df.columns:
        raise ValueError(
            f"Expected label column '{label_col_ps}' in PaySim dataset. "
            f"Columns found: {list(paysim_df.columns)}"
        )

    paysim_df[label_col_ps] = paysim_df[label_col_ps].astype(int)
    print(paysim_df[label_col_ps].value_counts())

    numeric_cols_ps = paysim_df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col_ps in numeric_cols_ps:
        numeric_cols_ps.remove(label_col_ps)

    X_ps = paysim_df[numeric_cols_ps].copy()
    y_ps = paysim_df[label_col_ps].copy()

    print("Numeric columns used for PaySim:", numeric_cols_ps)
    print("X shape:", X_ps.shape, "y shape:", y_ps.shape)

    scaler_ps = StandardScaler()
    X_ps_scaled = scaler_ps.fit_transform(X_ps)
    X_ps_scaled_df = pd.DataFrame(
        X_ps_scaled.astype("float32"),  # float32 to save RAM
        columns=numeric_cols_ps
    )

    SEQ_LEN = args.paysim_seq_len
    STRIDE = args.paysim_stride
    MAX_SEQS = args.paysim_max_sequences

    def make_sequences(features_df, labels, seq_len=30, stride=10, max_sequences=None):
        X_seqs = []
        y_seqs = []
        count = 0
        n = len(features_df)
        for start in range(0, n - seq_len + 1, stride):
            end = start + seq_len
            window_X = features_df.iloc[start:end].values.astype("float32")
            window_y = labels.iloc[start:end].values
            seq_label = 1 if np.any(window_y == 1) else 0
            X_seqs.append(window_X)
            y_seqs.append(seq_label)
            count += 1
            if max_sequences is not None and count >= max_sequences:
                break
        return np.array(X_seqs, dtype="float32"), np.array(y_seqs, dtype="int32")

    print(f"Building PaySim sequences with seq_len={SEQ_LEN}, "
          f"stride={STRIDE}, max_sequences={MAX_SEQS} ...")
    X_ps_seq, y_ps_seq = make_sequences(
        X_ps_scaled_df, y_ps,
        seq_len=SEQ_LEN,
        stride=STRIDE,
        max_sequences=MAX_SEQS
    )
    print("Sequence shape:", X_ps_seq.shape, "Labels shape:", y_ps_seq.shape)
    print(pd.Series(y_ps_seq).value_counts())

    X_train_ps, X_test_ps, y_train_ps, y_test_ps = train_test_split(
        X_ps_seq, y_ps_seq, test_size=0.2, random_state=args.seed, stratify=y_ps_seq
    )

    print("Train seq:", X_train_ps.shape, "Test seq:", X_test_ps.shape)

    timesteps = X_train_ps.shape[1]
    n_features_ps = X_train_ps.shape[2]

    lstm_ps = Sequential([
        LSTM(64, input_shape=(timesteps, n_features_ps), return_sequences=True),
        Dropout(0.3),
        LSTM(32),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    lstm_ps.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    print(lstm_ps.summary())

    history_ps = lstm_ps.fit(
        X_train_ps, y_train_ps,
        validation_split=0.2,
        epochs=5,
        batch_size=256,
        verbose=1
    )

    y_proba_ps = lstm_ps.predict(X_test_ps).ravel()
    y_pred_ps = (y_proba_ps >= 0.5).astype(int)

    evaluate_binary_clf(y_test_ps, y_pred_ps, y_proba_ps, name="PaySim LSTM")
    _ = plot_roc(y_test_ps, y_proba_ps, title="PaySim LSTM ROC")

    def detect_fraud_paysim_sequences(new_sequences, model, threshold=0.5):
        arr = np.asarray(new_sequences, dtype="float32")
        if arr.ndim != 3:
            raise ValueError(
                "Expected new_sequences to have 3 dimensions "
                "(n_seq, timesteps, n_features)."
            )
        proba = model.predict(arr).ravel()
        preds = (proba >= threshold).astype(int)
        return proba, preds

    paysim_sample_X = X_test_ps[:5]
    paysim_proba_sample, paysim_pred_sample = detect_fraud_paysim_sequences(
        paysim_sample_X, lstm_ps, threshold=0.5
    )
    print("\nSample PaySim sequence fraud probabilities:", paysim_proba_sample)
    print("Sample PaySim sequence fraud predictions:", paysim_pred_sample)

    # =========================================================
    # 3. HMOG – 1D CNN + XAI
    # =========================================================
    print("\n================ HMOG – 1D CNN + XAI ================")
    print(hmog_df.head())

    label_col_hm = "is_fraud"
    if label_col_hm not in hmog_df.columns:
        raise ValueError(
            f"Expected label column '{label_col_hm}' in HMOG dataset. "
            f"Columns found: {list(hmog_df.columns)}"
        )

    hmog_df[label_col_hm] = hmog_df[label_col_hm].astype(int)
    print(hmog_df[label_col_hm].value_counts())

    numeric_cols_hm = hmog_df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col_hm in numeric_cols_hm:
        numeric_cols_hm.remove(label_col_hm)

    X_hm = hmog_df[numeric_cols_hm].copy()
    y_hm = hmog_df[label_col_hm].copy()

    print("Numeric columns used for HMOG:", numeric_cols_hm)
    print("X_hm shape:", X_hm.shape, "y_hm shape:", y_hm.shape)

    scaler_hm = StandardScaler()
    X_hm_scaled = scaler_hm.fit_transform(X_hm)

    n_samples_hm, n_features_hm = X_hm_scaled.shape
    X_hm_cnn = X_hm_scaled.reshape(n_samples_hm, n_features_hm, 1)

    X_train_hm, X_test_hm, y_train_hm, y_test_hm = train_test_split(
        X_hm_cnn, y_hm, test_size=0.2, random_state=args.seed, stratify=y_hm
    )

    print("Train HMOG:", X_train_hm.shape, "Test HMOG:", X_test_hm.shape)

    cnn_hm = Sequential([
        Conv1D(32, kernel_size=3, activation="relu", input_shape=(n_features_hm, 1)),
        BatchNormalization(),
        GlobalMaxPooling1D(),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    cnn_hm.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    print(cnn_hm.summary())

    history_hm = cnn_hm.fit(
        X_train_hm, y_train_hm,
        validation_split=0.2,
        epochs=10,
        batch_size=128,
        verbose=1
    )

    y_proba_hm = cnn_hm.predict(X_test_hm).ravel()
    y_pred_hm = (y_proba_hm >= 0.5).astype(int)

    evaluate_binary_clf(y_test_hm, y_pred_hm, y_proba_hm, name="HMOG 1D-CNN")
    _ = plot_roc(y_test_hm, y_proba_hm, title="HMOG 1D-CNN ROC")

    # Global importance demo
    hmog_sample_X = X_test_hm[:32]
    importance_df_hm, grads_hm = explain_hmog_cnn(
        cnn_hm, hmog_sample_X, numeric_cols_hm
    )
    print("\nTop HMOG features by gradient importance:")
    print(importance_df_hm.head(10))

    plt.figure()
    sns.barplot(
        data=importance_df_hm.head(10),
        x="importance", y="feature", orient="h"
    )
    plt.title("Top 10 HMOG Features – Gradient-based Importance")
    plt.tight_layout()
    plt.show()

    # Per-sample explanations
    sample_batch = pd.DataFrame(
        X_test_hm.reshape(X_test_hm.shape[0], X_test_hm.shape[1]),
        columns=numeric_cols_hm
    ).iloc[:10].copy()

    new_result_hm, global_imp = detect_fraud_hmog_xai(
        sample_batch,
        scaler_hm,
        cnn_hm,
        explain_hmog_cnn,
        numeric_cols_hm=numeric_cols_hm,
        threshold=0.5,
        top_k=3,
        debug=True
    )

    true_labels = y_test_hm[:len(new_result_hm)]
    new_result_hm["true_label"] = true_labels

    print("\nPredictions on HMOG batch with explanations:\n")
    print(new_result_hm[["fraud_probability", "fraud_pred", "explanation", "true_label"]])

    print("\nGlobal HMOG feature importance (top 10):")
    print(global_imp.head(10))
    # ==========================================
    # 4. SAVE MODEL ARTIFACTS FOR API
    # ==========================================
    print("\nSaving model artifacts for API...")
    
    # 1. Save the Keras Model
    cnn_hm.save("cnn_hm.keras") 
    print(" - Saved cnn_hm.keras")

    # 2. Save the Scaler (to normalize new input data)
    joblib.dump(scaler_hm, "scaler_hm.pkl")
    print(" - Saved scaler_hm.pkl")

    # 3. Save the Column Names (to ensure correct input order)
    joblib.dump(numeric_cols_hm, "cols_hm.pkl")
    print(" - Saved cols_hm.pkl")

    print("Done! You can now run fraud_api.py to use this model.")


if __name__ == "__main__":
    main()
