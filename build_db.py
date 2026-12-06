"""Part B, Tasks 1 and 2: Build constrained SQLite database data/care.db and prove constraints."""
import os
import sqlite3

import pandas as pd

DB_PATH = "data/care.db"


def open_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign key enforcement enabled."""
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_database(db_path: str = DB_PATH) -> pd.DataFrame:
    """Create schema from schema.sql, load clean CSVs, and return db_counts DataFrame."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    if os.path.exists(db_path):
        os.remove(db_path)

    with open("schema.sql", encoding="utf-8") as f:
        schema_sql = f.read()

    con = open_connection(db_path)
    try:
        con.executescript(schema_sql)
        con.execute("PRAGMA foreign_keys = ON")

        plans = pd.read_csv("data/plans.csv")
        plans.to_sql("plans", con, if_exists="append", index=False)

        subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
        subs_db = pd.DataFrame({
            "subscriber_id": subs["subscriber_id"],
            "name": subs["name"],
            "phone": subs["phone"],
            "city": subs["city"],
            "plan_id": subs["plan_id"],
            "contract": subs["contract"],
            "tenure_months": subs["tenure_months"].astype(int),
            "monthly_charges_inr": subs["monthly_charges_inr"].astype(float),
            "support_calls_30d": subs["support_calls_30d"].astype(int),
            "autopay": subs["autopay"].map({"Yes": 1, "No": 0}).astype(int),
            "signup_date": subs["signup_date"].replace({"": None}),
            "cancellation_reason": subs["cancellation_reason"].replace({"": None}),
            "retention_offer_declined": subs["retention_offer_declined"].astype(int),
            "churned": subs["churned"].astype(int),
        })
        subs_db.to_sql("subscribers", con, if_exists="append", index=False)

        agents = pd.read_csv("data/agents.csv")
        agents.to_sql("agents", con, if_exists="append", index=False)

        tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
        tickets_db = pd.DataFrame({
            "ticket_id": tickets["ticket_id"],
            "subscriber_id": tickets["subscriber_id"],
            "created_at": tickets["created_at"],
            "category": tickets["category"],
            "channel": tickets["channel"],
            "priority": tickets["priority"],
            "city": tickets["city"],
            "agent_id": tickets["agent_id"],
            "resolution_hours": pd.to_numeric(
                tickets["resolution_hours"].replace({"": None}), errors="coerce"
            ),
            "text": tickets["text"],
        })
        tickets_db.to_sql("tickets", con, if_exists="append", index=False)

        usage = pd.read_csv("data/clean/monthly_usage.csv")
        usage.to_sql("monthly_usage", con, if_exists="append", index=False)

        con.commit()

        tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
        counts = [
            (tbl, con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
            for tbl in tables
        ]
        return pd.DataFrame(counts, columns=["table", "rows"])
    finally:
        con.close()


def run_constraint_tests(db_path: str = DB_PATH) -> pd.DataFrame:
    """Attempt five invalid inserts and one defaults check, rolling back every test."""
    con = open_connection(db_path)
    results = []
    try:
        existing_phone = con.execute(
            "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
        ).fetchone()[0]

        sub_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        tests = [
            (
                "fk_unknown_plan",
                sub_sql,
                ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month",
                 12, 499.0, 0, 1, "2025-10-01", None, 0, 0),
            ),
            (
                "pk_duplicate",
                sub_sql,
                ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month",
                 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
            ),
            (
                "unique_phone",
                sub_sql,
                ("S9992", "Test User", existing_phone, "Delhi", "P01", "month-to-month",
                 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
            ),
            (
                "not_null_name",
                sub_sql,
                ("S9993", None, "9000000003", "Delhi", "P01", "month-to-month",
                 12, 299.0, 0, 1, "2025-10-01", None, 0, 0),
            ),
            (
                "fk_unknown_subscriber",
                """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel,
                    priority, city, agent_id, resolution_hours, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app",
                 "Low", "Delhi", "A01", 10.0, "Test ticket"),
            ),
        ]

        for name, sql, params in tests:
            con.execute("BEGIN")
            try:
                con.execute(sql, params)
                con.rollback()
                results.append({"test": name, "raised": False, "message": "NO_ERROR_RAISED"})
            except sqlite3.IntegrityError as exc:
                con.rollback()
                results.append({"test": name, "raised": True, "message": str(exc)})

        # Sixth row: defaults check, rolled back after reading back
        con.execute("BEGIN")
        try:
            con.execute(
                """
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, plan_id, contract,
                    tenure_months, monthly_charges_inr, autopay,
                    signup_date, cancellation_reason, retention_offer_declined, churned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("S9994", "Default User", "9000000004", "Delhi", "P01", "month-to-month",
                 12, 299.0, 1, "2025-10-01", None, 0, 0),
            )
            country, calls = con.execute(
                "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
            ).fetchone()
            results.append(
                {
                    "test": "defaults",
                    "raised": False,
                    "message": f"country={country};support_calls_30d={calls}",
                }
            )
        finally:
            con.rollback()

        return pd.DataFrame(results, columns=["test", "raised", "message"])
    finally:
        con.close()


def main():
    """Build data/care.db, write outputs/db_counts.csv and outputs/constraint_tests.csv."""
    counts_df = load_database(DB_PATH)
    counts_df.to_csv("outputs/db_counts.csv", index=False)
    print("Wrote outputs/db_counts.csv:")
    print(counts_df.to_string(index=False))

    tests_df = run_constraint_tests(DB_PATH)
    tests_df.to_csv("outputs/constraint_tests.csv", index=False)
    print("Wrote outputs/constraint_tests.csv:")
    print(tests_df.to_string(index=False))


if __name__ == "__main__":
    main()
