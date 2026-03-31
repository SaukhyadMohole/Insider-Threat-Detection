"""
Behaviour-Based Insider Threat Detection System
================================================
Detects anomalous user activity (potential insider threats) by:
  1. Loading logon & file-access logs
  2. Engineering behavioural features per user
  3. Profiling normal vs. abnormal behaviour
  4. Running Isolation Forest for anomaly detection
  5. Visualising and reporting results

Dependencies:  pandas, numpy, scikit-learn, matplotlib
"""

# ─── imports ─────────────────────────────────────────────────────────
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# Use a non-interactive backend when no display is available, fall back
# gracefully so the script also works in notebooks / IDEs.
matplotlib.use("Agg")  # non-interactive: save to file only


# =====================================================================
# Step 1 – Generate sample data (if CSV files don't exist yet)
# =====================================================================
def ensure_datasets_exist() -> None:
    """Run the data generator if CSVs are missing."""
    if not os.path.exists("logon_sample.csv") or not os.path.exists("file_sample.csv"):
        print("📂 CSV files not found – generating sample data …")
        from generate_data import generate_logon_data, generate_file_data
        generate_logon_data()
        generate_file_data()
        print()


# =====================================================================
# Step 2 – Load datasets
# =====================================================================
def load_data():
    """
    Load logon_sample.csv and file_sample.csv into DataFrames.
    Display head rows and check for missing values.
    """
    print("=" * 65)
    print("STEP 2 – LOADING DATASETS")
    print("=" * 65)

    logon_df = pd.read_csv("logon_sample.csv")
    file_df  = pd.read_csv("file_sample.csv")

    print("\n── logon_sample.csv (first 5 rows) ──")
    print(logon_df.head().to_string(index=False))
    print(f"\nShape : {logon_df.shape}")
    print(f"Missing values:\n{logon_df.isnull().sum()}\n")

    print("── file_sample.csv (first 5 rows) ──")
    print(file_df.head().to_string(index=False))
    print(f"\nShape : {file_df.shape}")
    print(f"Missing values:\n{file_df.isnull().sum()}\n")

    return logon_df, file_df


# =====================================================================
# Step 3 – Data Preprocessing
# =====================================================================
def preprocess(logon_df: pd.DataFrame, file_df: pd.DataFrame):
    """
    • Convert 'date' column to datetime
    • Extract hour and day
    • Sort by user and time
    """
    print("=" * 65)
    print("STEP 3 – DATA PREPROCESSING")
    print("=" * 65)

    for df, name in [(logon_df, "logon"), (file_df, "file")]:
        df["date"] = pd.to_datetime(df["date"])
        df["hour"] = df["date"].dt.hour
        df["day"]  = df["date"].dt.date
        df.sort_values(by=["user", "date"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        print(f"\n[✓] {name}_df  – datetime converted, hour/day extracted, sorted")

    print()
    return logon_df, file_df


# =====================================================================
# Step 4 – Feature Engineering
# =====================================================================
def engineer_features(logon_df: pd.DataFrame, file_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-user behavioural features and merge into a single DataFrame.

    Logon features:
        login_count         – total logins per user
        avg_login_hour      – mean login hour
        after_hours_logins  – logins outside 6 AM – 8 PM
        after_hours_ratio   – fraction of logins that are after-hours

    File features:
        file_access_count   – total file operations
        file_copy_count     – number of 'copy' actions
        copy_ratio          – copy_count / access_count
    """
    print("=" * 65)
    print("STEP 4 – FEATURE ENGINEERING")
    print("=" * 65)

    # ── logon features ───────────────────────────────────────────────
    logon_only = logon_df[logon_df["activity"] == "Logon"].copy()

    login_count = logon_only.groupby("user").size().rename("login_count")

    avg_login_hour = (
        logon_only.groupby("user")["hour"]
        .mean()
        .rename("avg_login_hour")
    )

    # After-hours flag: hour < 6 or hour > 20
    logon_only["after_hours"] = (
        (logon_only["hour"] < 6) | (logon_only["hour"] > 20)
    ).astype(int)

    after_hours_logins = (
        logon_only.groupby("user")["after_hours"]
        .sum()
        .rename("after_hours_logins")
    )

    logon_features = pd.concat(
        [login_count, avg_login_hour, after_hours_logins], axis=1
    ).reset_index()

    logon_features["after_hours_ratio"] = (
        logon_features["after_hours_logins"] / logon_features["login_count"]
    ).fillna(0)

    print("\n[✓] Logon features computed")
    print(logon_features.head().to_string(index=False))

    # ── file features ────────────────────────────────────────────────
    file_access_count = file_df.groupby("user").size().rename("file_access_count")

    file_copy_count = (
        file_df[file_df["activity"] == "copy"]
        .groupby("user")
        .size()
        .rename("file_copy_count")
    )

    file_features = pd.concat(
        [file_access_count, file_copy_count], axis=1
    ).reset_index()

    file_features["file_copy_count"] = file_features["file_copy_count"].fillna(0).astype(int)

    file_features["copy_ratio"] = (
        file_features["file_copy_count"] / file_features["file_access_count"]
    ).fillna(0)

    print("\n[✓] File features computed")
    print(file_features.head().to_string(index=False))

    # ── merge ────────────────────────────────────────────────────────
    features_df = logon_features.merge(file_features, on="user", how="outer").fillna(0)

    print("\n[✓] Merged feature set")
    print(features_df.to_string(index=False))
    print()

    return features_df


# =====================================================================
# Step 5 – Behaviour Profiling
# =====================================================================
def profile_behaviour(features_df: pd.DataFrame) -> tuple:
    """
    Aggregate & normalise features to create a behaviour profile matrix.
    Returns (features_df with profile columns, scaler, scaled numpy array).
    """
    print("=" * 65)
    print("STEP 5 – BEHAVIOUR PROFILING")
    print("=" * 65)

    feature_cols = [
        "login_count", "avg_login_hour", "after_hours_logins",
        "after_hours_ratio", "file_access_count", "file_copy_count",
        "copy_ratio",
    ]

    # Normalise with StandardScaler (zero-mean, unit-variance)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df[feature_cols])

    print("\n[✓] Features normalised (StandardScaler)")
    print(f"    Shape of feature matrix: {X_scaled.shape}")

    # Attach normalised values for inspection
    norm_df = pd.DataFrame(
        X_scaled,
        columns=[f"{c}_norm" for c in feature_cols],
    )
    profile_df = pd.concat([features_df.reset_index(drop=True), norm_df], axis=1)

    print("\n── Normalised behaviour profiles (first 5) ──")
    print(profile_df[[
        "user", "login_count_norm", "after_hours_ratio_norm",
        "file_access_count_norm", "copy_ratio_norm"
    ]].head().to_string(index=False))
    print()

    return profile_df, scaler, X_scaled


# =====================================================================
# Step 6 – Anomaly Detection (Isolation Forest)
# =====================================================================
def detect_anomalies(
    profile_df: pd.DataFrame,
    X_scaled: np.ndarray,
    contamination: float = 0.15,
) -> pd.DataFrame:
    """
    Train an Isolation Forest on the normalised feature matrix.
    Adds 'anomaly_score' and 'anomaly_label' columns.

    Labels:
        -1 → anomaly (potential insider threat)
         1 → normal
    """
    print("=" * 65)
    print("STEP 6 – ANOMALY DETECTION (Isolation Forest)")
    print("=" * 65)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )

    model.fit(X_scaled)

    # Raw anomaly scores (lower = more anomalous)
    profile_df["anomaly_score"] = model.decision_function(X_scaled)

    # Labels: -1 = anomaly, 1 = normal
    profile_df["anomaly_label"] = model.predict(X_scaled)

    print(f"\n[✓] Isolation Forest trained  (contamination={contamination})")
    print(f"    Total users  : {len(profile_df)}")
    print(f"    Anomalies    : {(profile_df['anomaly_label'] == -1).sum()}")
    print(f"    Normal       : {(profile_df['anomaly_label'] ==  1).sum()}")
    print()

    return profile_df


# =====================================================================
# Step 7 – Output Results
# =====================================================================
def output_results(profile_df: pd.DataFrame) -> None:
    """Print detailed results: suspicious users and full score table."""
    print("=" * 65)
    print("STEP 7 – RESULTS")
    print("=" * 65)

    display_cols = [
        "user", "login_count", "avg_login_hour", "after_hours_logins",
        "after_hours_ratio", "file_access_count", "file_copy_count",
        "copy_ratio", "anomaly_score", "anomaly_label",
    ]

    # ── detected anomalies ───────────────────────────────────────────
    anomalies = profile_df[profile_df["anomaly_label"] == -1][display_cols]

    print("\n🚨  DETECTED ANOMALOUS / SUSPICIOUS USERS:")
    print("-" * 65)
    if anomalies.empty:
        print("   No anomalies detected.")
    else:
        print(anomalies.to_string(index=False))

    # ── full table ───────────────────────────────────────────────────
    print("\n\n📊  FULL USER BEHAVIOUR SUMMARY:")
    print("-" * 65)
    print(
        profile_df[display_cols]
        .sort_values("anomaly_score")
        .to_string(index=False)
    )
    print()


# =====================================================================
# Step 8 – Visualisation
# =====================================================================
def visualise(profile_df: pd.DataFrame) -> None:
    """
    Scatter plot: login_count vs file_access_count
    Anomalies highlighted in red; normal users in teal.
    """
    print("=" * 65)
    print("STEP 8 – VISUALISATION")
    print("=" * 65)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Insider Threat Detection – Behaviour Analysis",
                 fontsize=15, fontweight="bold")

    normal  = profile_df[profile_df["anomaly_label"] ==  1]
    anomaly = profile_df[profile_df["anomaly_label"] == -1]

    # ── Plot 1: login_count vs file_access_count ─────────────────────
    ax = axes[0]
    ax.scatter(normal["login_count"], normal["file_access_count"],
               c="#2ec4b6", edgecolors="k", s=80, label="Normal", alpha=0.8)
    ax.scatter(anomaly["login_count"], anomaly["file_access_count"],
               c="#e71d36", edgecolors="k", s=120, marker="X",
               label="Anomaly", alpha=0.9)

    # Annotate anomalous users
    for _, row in anomaly.iterrows():
        ax.annotate(row["user"],
                     (row["login_count"], row["file_access_count"]),
                     textcoords="offset points", xytext=(6, 6),
                     fontsize=8, color="#e71d36", fontweight="bold")

    ax.set_xlabel("Login Count", fontsize=11)
    ax.set_ylabel("File Access Count", fontsize=11)
    ax.set_title("Login Count vs File Access Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Plot 2: after_hours_ratio vs copy_ratio ──────────────────────
    ax = axes[1]
    ax.scatter(normal["after_hours_ratio"], normal["copy_ratio"],
               c="#2ec4b6", edgecolors="k", s=80, label="Normal", alpha=0.8)
    ax.scatter(anomaly["after_hours_ratio"], anomaly["copy_ratio"],
               c="#e71d36", edgecolors="k", s=120, marker="X",
               label="Anomaly", alpha=0.9)

    for _, row in anomaly.iterrows():
        ax.annotate(row["user"],
                     (row["after_hours_ratio"], row["copy_ratio"]),
                     textcoords="offset points", xytext=(6, 6),
                     fontsize=8, color="#e71d36", fontweight="bold")

    ax.set_xlabel("After-Hours Login Ratio", fontsize=11)
    ax.set_ylabel("File Copy Ratio", fontsize=11)
    ax.set_title("After-Hours Ratio vs Copy Ratio")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    # Save plot to file
    plot_path = "threat_detection_results.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"\n[✓] Plot saved → {plot_path}")

    # plt.show()  # uncomment if running interactively
    print("[✓] Visualisation complete\n")


# =====================================================================
# Step 9 – Output Explanation
# =====================================================================
def explain_output(profile_df: pd.DataFrame) -> None:
    """Print a plain-English explanation of the results."""
    print("=" * 65)
    print("OUTPUT EXPLANATION")
    print("=" * 65)

    anomalies = profile_df[profile_df["anomaly_label"] == -1]
    n_anomaly = len(anomalies)
    n_total   = len(profile_df)

    print(f"""
The Isolation Forest algorithm analysed behavioural features for
{n_total} users and flagged {n_anomaly} as anomalous (potential insider threats).

Key features used for detection:
  • login_count          – Total number of logins over the period
  • avg_login_hour       – Average hour of login (24-hr format)
  • after_hours_logins   – Logins outside normal hours (before 6 AM / after 8 PM)
  • after_hours_ratio    – Fraction of logins that are after-hours
  • file_access_count    – Total file operations performed
  • file_copy_count      – Number of file-copy actions
  • copy_ratio           – Fraction of file actions that are copies

How Isolation Forest works:
  The algorithm randomly partitions data points. Anomalies are
  isolated in fewer partitions (shorter path length) because their
  feature values differ significantly from the majority.

  • anomaly_label = -1  →  Flagged as ANOMALY
  • anomaly_label =  1  →  Normal behaviour
  • anomaly_score        →  Lower score = more anomalous

Flagged users typically exhibit:
  ✗ Unusually high login counts (multiple sessions per day)
  ✗ High after-hours login ratios (late-night access)
  ✗ Excessive file copying (high copy_ratio)
""")

    if n_anomaly > 0:
        print("Suspicious users detected:")
        for _, row in anomalies.iterrows():
            print(
                f"  🔴 {row['user']}  |  logins: {int(row['login_count'])}  "
                f"|  after-hrs ratio: {row['after_hours_ratio']:.2f}  "
                f"|  copies: {int(row['file_copy_count'])}  "
                f"|  copy ratio: {row['copy_ratio']:.2f}  "
                f"|  score: {row['anomaly_score']:.4f}"
            )
    print()


# =====================================================================
# Main Pipeline
# =====================================================================
def main():
    print("\n" + "█" * 65)
    print("  BEHAVIOUR-BASED INSIDER THREAT DETECTION SYSTEM")
    print("█" * 65 + "\n")

    # Step 1 – Ensure sample data exists
    ensure_datasets_exist()

    # Step 2 – Load data
    logon_df, file_df = load_data()

    # Step 3 – Preprocess
    logon_df, file_df = preprocess(logon_df, file_df)

    # Step 4 – Feature engineering
    features_df = engineer_features(logon_df, file_df)

    # Step 5 – Behaviour profiling
    profile_df, scaler, X_scaled = profile_behaviour(features_df)

    # Step 6 – Anomaly detection
    profile_df = detect_anomalies(profile_df, X_scaled)

    # Step 7 – Output results
    output_results(profile_df)

    # Step 8 – Visualisation
    visualise(profile_df)

    # Step 9/10 – Explanation
    explain_output(profile_df)

    print("=" * 65)
    print("✅  Pipeline complete.")
    print("=" * 65)


if __name__ == "__main__":
    main()
