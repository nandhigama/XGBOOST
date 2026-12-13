"""
XGBoost training script — written step-by-step so you can learn it.

Goal: predict the `category` column.

Run it:
    pip install pandas numpy scikit-learn xgboost sentence-transformers joblib
    python train_xgboost_simple.py                      # fast version (no embeddings)
    python train_xgboost_simple.py --use-embedding      # with BAAI/bge-m3 text embeddings
    python train_xgboost_simple.py --use-embedding --pca 128   # embeddings shrunk to 128 dims

Input  (in this folder):  train.csv, validation.csv, testing.csv
Output (in output/):      *_encoded.csv, testing_predictions.csv,
                          xgb_model.json, preprocessing.joblib, config.json

The 10 steps below in main() are the whole pipeline. Each step is ONE
small method, so you can read/debug/learn one step at a time.
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


# =====================================================================
# CONFIG — change behaviour here (or via command-line flags)
# =====================================================================
DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "output"

FILES = {
    "train": "train.csv",
    "validation": "validation.csv",
    "testing": "testing.csv",
}

USE_EMBEDDING = False      # False = skip embeddings (fast). True = turn them on.
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"         #"BAAI/bge-m3"
PCA_DIM = 0                # 0 = keep all 1024 embedding dims. e.g. 128 = shrink them.

TARGET = "category"        # the column we predict

# Text columns -> turned into embeddings (only used if USE_EMBEDDING is True)
TEXT_COLS = ["description", "errorMsg"]

# Categorical columns -> turned into integer codes (0, 1, 2, ...)
CAT_COLS = [
    "method", "status", "mode", "vendor", "allowPolicyFlowRules",
    "rollback.rollbackInitiated", "requiresConversion", "converted",
]

# Numeric columns -> used as-is
NUM_COLS = ["priority"]


# =====================================================================
# STEP 1 — LOAD DATA
# Read one CSV and tidy it: drop rows without a target, fill missing
# categories with "MISSING", and force `priority` to be numeric.
# =====================================================================
def step1_load_data(filepath: Path) -> pd.DataFrame:
    # Detect separator: comma or tab (some exports use tabs)
    with open(filepath, encoding="utf-8-sig") as f:
        sep = "\t" if "\t" in f.readline() else ","

    # Read everything as text first so we control the cleaning ourselves
    df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig", dtype=str)
    df.columns = df.columns.str.strip()

    # Every file must contain these columns
    required = [TARGET, *CAT_COLS, *NUM_COLS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{filepath.name} is missing columns: {missing}")

    # Rows with no target cannot be used for training/testing
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    df[TARGET] = df[TARGET].str.strip()

    # Categorical columns: trim spaces, fill blanks with "MISSING"
    for col in CAT_COLS:
        df[col] = df[col].fillna("MISSING").astype(str).str.strip()

    # Numeric columns: convert to numbers (bad values become NaN)
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# =====================================================================
# STEP 2 — ENCODE THE TARGET (category -> 0, 1, 2, ...)
# XGBoost can only train on numbers, so "Transaction" -> 0, etc.
# The encoder is LEARNED FROM TRAIN ONLY (never from validation/test)
# so nothing leaks from the future into training.
# =====================================================================
def step2_encode_target(train_df: pd.DataFrame, data: dict):
    encoder = LabelEncoder().fit(train_df[TARGET])

    # Safety check: validation/test must not contain unseen categories
    for name, df in data.items():
        unseen = set(df[TARGET]) - set(encoder.classes_)
        if unseen:
            raise ValueError(f"{FILES[name]} has categories not in train.csv: {unseen}")

    # Apply the same encoding to every split
    y = {name: encoder.transform(df[TARGET]) for name, df in data.items()}
    return encoder, y


# =====================================================================
# STEP 3 — ENCODE CATEGORICAL COLUMNS
# Example: vendor "ERICSSON" -> 0, "NOKIA" -> 1, ...
# Split into FIT (learn the mapping from train) and APPLY (use it on
# any split). A value never seen in train becomes NaN (missing),
# which XGBoost handles natively.
# =====================================================================
def step3a_fit_categorical_mappings(train_df: pd.DataFrame) -> dict:
    """Learn one mapping per categorical column, from train only."""
    return {col: sorted(train_df[col].unique().tolist()) for col in CAT_COLS}


def step3b_apply_categorical_encoding(df: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    """Use the mappings to replace each category with its integer code."""
    codes = pd.DataFrame(
        {
            col: pd.Categorical(df[col], categories=mappings[col]).codes
            for col in CAT_COLS
        }
    ).replace(-1, np.nan)  # -1 means "unseen value" -> make it missing (NaN)

    # Final feature table so far: categorical codes + numeric columns
    return pd.concat([codes, df[NUM_COLS]], axis=1)


# =====================================================================
# STEP 4 — CLEAN TEXT (prepare text before embedding)
# Replace site-specific IDs/IPs with placeholders, e.g.
#   "[ManagedElement=884438_SEATTLE, ...]" -> "<object>"
#   "10.41.95.18" -> "<ip>"
# This stops the embedding model memorising site IDs and forces it to
# focus on the actual error wording. 4-digit error codes are KEPT
# because they are very predictive (e.g. "Error 6143").
# =====================================================================
def step4_clean_text(text: str) -> str:
    text = re.sub(r"\[?ManagedElement=[^\]]*\]?", " <object> ", text)
    text = re.sub(r"PLMN-PLMN/\S+", " <object> ", text)
    text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b", " <ip> ", text)
    text = re.sub(r"\d{5,}(_[A-Z]+)?", " <id> ", text)  # keeps 4-digit error codes
    return re.sub(r"\s+", " ", text).strip()


# =====================================================================
# STEP 5 — CREATE EMBEDDINGS
# Turn each text into a list of 1024 numbers (a "vector") that captures
# its meaning. Similar error messages get similar vectors.
# Duplicate texts are embedded only ONCE, then mapped back to rows —
# this can save a lot of time on repetitive logs.
# =====================================================================
def step5_load_embedding_model(model_name: str, max_length: int):
    """Load BAAI/bge-m3 once. Imported lazily so the fast path has no cost."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    model.max_seq_length = max_length
    return model


def step5_embed_texts(model, texts: list, batch_size: int) -> np.ndarray:
    """Embed each unique text once, then expand back to one vector per row."""
    unique_texts = list(dict.fromkeys(texts))
    vectors = model.encode(
        unique_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    position = {t: i for i, t in enumerate(unique_texts)}
    return vectors[[position[t] for t in texts]]


def step5_reduce_with_pca(embeddings: dict, pca_dim: int):
    """
    Optionally shrink embedding size with PCA (fitted on train only).
    embeddings: {"train": array, "validation": array, "testing": array}
    Returns (reduced_embeddings, fitted_pca_or_None).
      pca_dim = 0  -> keep all dimensions, returns embeddings unchanged.
      pca_dim = 128 -> every text becomes 128 numbers instead of 1024.
    """
    if not pca_dim:
        return embeddings, None

    n = min(pca_dim, *embeddings["train"].shape)
    pca = PCA(n_components=n, random_state=42).fit(embeddings["train"])
    reduced = {name: pca.transform(vec) for name, vec in embeddings.items()}
    return reduced, pca


# =====================================================================
# STEP 6 — COMBINE CATEGORICAL FEATURES + EMBEDDINGS
# Glue the tables side-by-side into ONE feature table per split:
#   [method_code, status_code, ..., priority, description_emb_0, ...]
# This combined table is exactly what XGBoost will train on.
# =====================================================================
def step6_combine_features(base_df: pd.DataFrame, embedding_array, prefix: str) -> pd.DataFrame:
    emb_cols = [f"{prefix}_emb_{i}" for i in range(embedding_array.shape[1])]
    emb_df = pd.DataFrame(embedding_array, columns=emb_cols)
    return pd.concat([base_df.reset_index(drop=True), emb_df], axis=1)


def build_all_features(data: dict, use_embedding: bool, pca_dim: int, batch_size: int, max_length: int):
    """
    Orchestrator for Steps 3 + 5 + 6: builds the final feature table (X)
    for train / validation / testing.

    Returns (X, mappings, pca_models)
      X          : {"train": DataFrame, "validation": ..., "testing": ...}
      mappings   : categorical mappings (needed later to encode new data)
      pca_models : fitted PCA per text column (empty if embeddings are off)
    """
    # --- Step 3: categorical encoding for every split ---
    mappings = step3a_fit_categorical_mappings(data["train"])
    X = {name: step3b_apply_categorical_encoding(df, mappings) for name, df in data.items()}

    # --- Steps 5 + 6: embeddings, then combine (only if switched on) ---
    pca_models = {}
    if use_embedding:
        model = step5_load_embedding_model(EMBEDDING_MODEL, max_length)
        for col in TEXT_COLS:
            embeddings = {}
            for name, df in data.items():
                print(f"Embedding '{col}' ({name}) ...")
                cleaned = [step4_clean_text(t) for t in df[col].fillna("")]
                embeddings[name] = step5_embed_texts(model, cleaned, batch_size)

            embeddings, pca = step5_reduce_with_pca(embeddings, pca_dim)
            if pca is not None:
                pca_models[col] = pca

            for name in X:
                X[name] = step6_combine_features(X[name], embeddings[name], prefix=col)

    return X, mappings, pca_models


# =====================================================================
# STEP 7 — TRAIN XGBOOST
# - validation.csv is watched for early stopping: training stops when
#   validation score stops improving (prevents overfitting).
# - class weights are "balanced" so rare categories count more.
# =====================================================================
def step7_train_model(X_train, y_train, X_val, y_val):
    model = XGBClassifier(
        n_estimators=1000,        # max number of trees
        learning_rate=0.05,       # how much each tree corrects the last
        max_depth=4,              # keep trees shallow = less overfitting
        subsample=0.8,            # use 80% of rows per tree
        colsample_bytree=0.5,     # use 50% of features per tree
        reg_lambda=2.0,           # regularisation
        tree_method="hist",       # fast histogram algorithm
        eval_metric="mlogloss",
        early_stopping_rounds=50, # stop if validation doesn't improve for 50 trees
        random_state=42,          # reproducible results
    )
    model.fit(
        X_train, y_train,
        sample_weight=compute_sample_weight("balanced", y_train),
        eval_set=[(X_val, y_val)],
        verbose=50,
    )
    return model


# =====================================================================
# STEP 8 — TEST / EVALUATE THE MODEL
# Print accuracy, a per-category report, and a confusion matrix.
# =====================================================================
def step8_evaluate_model(model, X, y, encoder, split_name: str):
    predictions = model.predict(X)
    labels = range(len(encoder.classes_))

    print(f"\n=== {split_name} ===")
    print(f"Accuracy: {accuracy_score(y, predictions):.4f}\n")
    print(classification_report(
        y, predictions, labels=labels,
        target_names=encoder.classes_, zero_division=0,
    ))
    print(pd.DataFrame(
        confusion_matrix(y, predictions, labels=labels),
        index=encoder.classes_, columns=encoder.classes_,
    ))


# =====================================================================
# STEP 9 — PREDICT ON TESTING SET + SAVE EVERYTHING
# Saves: predictions (with confidence), the model, the preprocessing
# objects (so future data can be encoded identically), and a config.
# =====================================================================
def step9_save_results(model, encoder, mappings, X, data, pca_models,
                       use_embedding, pca_dim, max_length, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Test predictions with confidence
    proba = model.predict_proba(X["testing"])
    result = data["testing"].copy()
    result["predicted_category"] = encoder.inverse_transform(proba.argmax(axis=1))
    result["confidence"] = proba.max(axis=1).round(4)
    result.to_csv(output_dir / "testing_predictions.csv", index=False)

    # Model + preprocessing + config
    model.save_model(str(output_dir / "xgb_model.json"))
    joblib.dump(
        {"target": encoder, "mappings": mappings, "pca": pca_models},
        output_dir / "preprocessing.joblib",
    )
    with open(output_dir / "config.json", "w") as f:
        json.dump(
            {
                "embedding_model": EMBEDDING_MODEL if use_embedding else None,
                "max_length": max_length,
                "pca": pca_dim,
                "features": list(X["train"].columns),
            },
            f, indent=2,
        )
    print(f"\nSaved everything to: {output_dir}")


# =====================================================================
# STEP 10 — RUN IT ALL (main)
# Just calls Steps 1-9 in order. Read top-to-bottom to follow the flow.
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Train XGBoost to predict `category`.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Folder with the CSVs")
    parser.add_argument("--use-embedding", action="store_true", default=USE_EMBEDDING,
                        help="Turn ON BAAI/bge-m3 text embeddings")
    parser.add_argument("--pca", type=int, default=PCA_DIM,
                        help="Shrink each embedding to N dims (0 = keep all 1024)")
    parser.add_argument("--batch-size", type=int, default=8, help="Embedding batch size")
    parser.add_argument("--max-length", type=int, default=1024, help="Max tokens per text")
    args = parser.parse_args()

    output_dir = args.data_dir / "output"

    # STEP 1 — Load data
    print("\n--- STEP 1: Load data ---")
    data = {name: step1_load_data(args.data_dir / f) for name, f in FILES.items()}
    for name, df in data.items():
        print(f"  {name}: {len(df)} rows")

    # STEP 2 — Encode target (category -> numbers)
    print("\n--- STEP 2: Encode target ---")
    encoder, y = step2_encode_target(data["train"], data)
    print(f"  Categories: {list(encoder.classes_)}")

    # STEPS 3+5+6 — Encode categoricals (+ embeddings), then combine
    print("\n--- STEPS 3+5+6: Build features (encode + embed + combine) ---")
    X, mappings, pca_models = build_all_features(
        data,
        use_embedding=args.use_embedding,
        pca_dim=args.pca,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    print(f"  Feature columns: {X['train'].shape[1]}")

    # Save encoded tables for inspection (features + true label)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in X:
        X[name].assign(label=y[name]).to_csv(output_dir / f"{name}_encoded.csv", index=False)

    # STEP 7 — Train
    print("\n--- STEP 7: Train XGBoost ---")
    model = step7_train_model(X["train"], y["train"], X["validation"], y["validation"])

    # STEP 8 — Test (evaluate on validation + testing)
    print("\n--- STEP 8: Evaluate ---")
    step8_evaluate_model(model, X["validation"], y["validation"], encoder, "validation")
    step8_evaluate_model(model, X["testing"], y["testing"], encoder, "testing")

    # STEP 9 — Save predictions, model, preprocessing, config
    print("\n--- STEP 9: Save results ---")
    step9_save_results(
        model, encoder, mappings, X, data, pca_models,
        use_embedding=args.use_embedding, pca_dim=args.pca,
        max_length=args.max_length, output_dir=output_dir,
    )

    print("\nDone. Read the methods above top-to-bottom to learn the pipeline.")


if __name__ == "__main__":
    main()
