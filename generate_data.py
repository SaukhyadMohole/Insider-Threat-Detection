"""
Step 1: Generate Sample Datasets
---------------------------------
Creates two CSV files with realistic synthetic data:
  - logon_sample.csv  (user login/logoff activity)
  - file_sample.csv   (file open/copy/write activity)

Includes both normal daytime behaviour AND suspicious patterns
(late-night logins, excessive file copying) for several users.
"""

import csv
import random
from datetime import datetime, timedelta

# ── reproducibility ──────────────────────────────────────────────────
random.seed(42)

# ── configuration ────────────────────────────────────────────────────
USERS = [f"user{i:03d}" for i in range(1, 21)]   # 20 users
PCS   = [f"PC-{i:03d}" for i in range(1, 16)]    # 15 workstations
DAYS  = 30                                         # one month of data
START_DATE = datetime(2025, 3, 1)

# Users who will exhibit suspicious behaviour
SUSPICIOUS_USERS = {"user003", "user007", "user012", "user018"}

FILENAMES = [
    "project_report.docx", "budget_2025.xlsx", "client_list.csv",
    "passwords.txt", "strategy_plan.pdf", "source_code.zip",
    "employee_records.csv", "financials_q1.xlsx", "design_specs.docx",
    "meeting_notes.txt", "credentials.json", "database_backup.sql",
    "api_keys.env", "marketing_plan.pptx", "sales_data.csv",
]


def _random_normal_hour() -> int:
    """Return a plausible working-hours timestamp (8 AM – 6 PM)."""
    return random.randint(8, 18)


def _random_suspicious_hour() -> int:
    """Return a late-night / early-morning hour (0–5 or 21–23)."""
    return random.choice(list(range(0, 6)) + list(range(21, 24)))


def generate_logon_data(path: str = "logon_sample.csv") -> None:
    """Generate login/logoff records and write to CSV."""
    rows = []
    row_id = 1

    for day_offset in range(DAYS):
        current_date = START_DATE + timedelta(days=day_offset)

        for user in USERS:
            pc = random.choice(PCS)

            if user in SUSPICIOUS_USERS:
                # ── suspicious: extra late-night sessions ─────────
                num_sessions = random.randint(2, 5)
                for _ in range(num_sessions):
                    hour = (
                        _random_suspicious_hour()
                        if random.random() < 0.6
                        else _random_normal_hour()
                    )
                    minute = random.randint(0, 59)
                    ts = current_date.replace(hour=hour, minute=minute)

                    rows.append([row_id, ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, "Logon"])
                    row_id += 1

                    logoff_ts = ts + timedelta(minutes=random.randint(10, 180))
                    rows.append([row_id, logoff_ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, "Logoff"])
                    row_id += 1
            else:
                # ── normal: 1–2 sessions during working hours ─────
                num_sessions = random.randint(1, 2)
                for _ in range(num_sessions):
                    hour = _random_normal_hour()
                    minute = random.randint(0, 59)
                    ts = current_date.replace(hour=hour, minute=minute)

                    rows.append([row_id, ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, "Logon"])
                    row_id += 1

                    logoff_ts = ts + timedelta(minutes=random.randint(30, 480))
                    rows.append([row_id, logoff_ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, "Logoff"])
                    row_id += 1

    # write CSV
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "date", "user", "pc", "activity"])
        writer.writerows(rows)

    print(f"[✓] {path}  →  {len(rows)} records written")


def generate_file_data(path: str = "file_sample.csv") -> None:
    """Generate file-access records and write to CSV."""
    rows = []
    row_id = 1

    for day_offset in range(DAYS):
        current_date = START_DATE + timedelta(days=day_offset)

        for user in USERS:
            pc = random.choice(PCS)

            if user in SUSPICIOUS_USERS:
                # ── suspicious: many file copies, late-night access ──
                num_actions = random.randint(8, 20)
                for _ in range(num_actions):
                    hour = (
                        _random_suspicious_hour()
                        if random.random() < 0.5
                        else _random_normal_hour()
                    )
                    minute = random.randint(0, 59)
                    ts = current_date.replace(hour=hour, minute=minute)
                    filename = random.choice(FILENAMES)
                    # bias toward "copy" for suspicious users
                    activity = random.choices(
                        ["open", "copy", "write"], weights=[2, 5, 1]
                    )[0]

                    rows.append([row_id, ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, filename, activity])
                    row_id += 1
            else:
                # ── normal: a few opens/writes per day ────────────
                num_actions = random.randint(1, 5)
                for _ in range(num_actions):
                    hour = _random_normal_hour()
                    minute = random.randint(0, 59)
                    ts = current_date.replace(hour=hour, minute=minute)
                    filename = random.choice(FILENAMES)
                    activity = random.choices(
                        ["open", "copy", "write"], weights=[5, 1, 3]
                    )[0]

                    rows.append([row_id, ts.strftime("%Y-%m-%d %H:%M:%S"),
                                 user, pc, filename, activity])
                    row_id += 1

    # write CSV
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "date", "user", "pc", "filename", "activity"])
        writer.writerows(rows)

    print(f"[✓] {path}  →  {len(rows)} records written")


# ── main ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    generate_logon_data()
    generate_file_data()
    print("\nDataset generation complete.")
