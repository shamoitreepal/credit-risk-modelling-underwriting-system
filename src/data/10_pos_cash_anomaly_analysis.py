
from pathlib import Path
import duckdb


# ============================================================
# 1. PATHS AND CONNECTION
# ============================================================

project_folder = Path(__file__).resolve().parents[2]

data_file = (
    project_folder
    / "data"
    / "raw"
    / "home_credit"
    / "POS_CASH_balance.csv"
)

report_folder = project_folder / "reports"
report_folder.mkdir(parents=True, exist_ok=True)

connection = duckdb.connect()

file_path = data_file.as_posix().replace("'", "''")


# ============================================================
# 2. INVESTIGATE FUTURE INSTALMENTS GREATER THAN TOTAL
# ============================================================

print("\n" + "=" * 65)
print("ANALYSIS OF UNUSUAL INSTALMENT COUNTS")
print("=" * 65)

anomaly_summary = connection.execute(f"""
    SELECT

        NAME_CONTRACT_STATUS,

        COUNT(*) AS unusual_records,

        COUNT(DISTINCT SK_ID_PREV)
            AS affected_applications,

        MIN(CNT_INSTALMENT) AS minimum_total,

        MAX(CNT_INSTALMENT) AS maximum_total,

        MIN(CNT_INSTALMENT_FUTURE) AS minimum_future,

        MAX(CNT_INSTALMENT_FUTURE) AS maximum_future

    FROM read_csv_auto('{file_path}')

    WHERE CNT_INSTALMENT_FUTURE > CNT_INSTALMENT

    GROUP BY NAME_CONTRACT_STATUS

    ORDER BY unusual_records DESC
""").fetchdf()

print(anomaly_summary.to_string(index=False))


# ============================================================
# 3. DISPLAY SAMPLE UNUSUAL RECORDS
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE UNUSUAL RECORDS")
print("=" * 65)

anomaly_examples = connection.execute(f"""
    SELECT

        SK_ID_PREV,
        SK_ID_CURR,
        MONTHS_BALANCE,
        CNT_INSTALMENT,
        CNT_INSTALMENT_FUTURE,
        NAME_CONTRACT_STATUS

    FROM read_csv_auto('{file_path}')

    WHERE CNT_INSTALMENT_FUTURE > CNT_INSTALMENT

    ORDER BY
        CNT_INSTALMENT_FUTURE - CNT_INSTALMENT DESC

    LIMIT 30
""").fetchdf()

print(anomaly_examples.to_string(index=False))


# ============================================================
# 4. CHECK STATUS CHANGES CHRONOLOGICALLY
# ============================================================

print("\n" + "=" * 65)
print("SAMPLE CONTRACT STATUS TIMELINES")
print("=" * 65)

status_timelines = connection.execute(f"""
    WITH selected_applications AS (

        SELECT

            SK_ID_PREV

        FROM read_csv_auto('{file_path}')

        GROUP BY SK_ID_PREV

        HAVING COUNT(DISTINCT NAME_CONTRACT_STATUS) > 1

        ORDER BY COUNT(*) DESC

        LIMIT 10
    )

    SELECT

        p.SK_ID_PREV,
        p.SK_ID_CURR,
        p.MONTHS_BALANCE,
        p.NAME_CONTRACT_STATUS,
        p.CNT_INSTALMENT,
        p.CNT_INSTALMENT_FUTURE

    FROM read_csv_auto('{file_path}') AS p

    INNER JOIN selected_applications AS s

        ON p.SK_ID_PREV = s.SK_ID_PREV

    ORDER BY
        p.SK_ID_PREV,
        p.MONTHS_BALANCE
""").fetchdf()

print(status_timelines.to_string(index=False))


# ============================================================
# 5. CHECK STATUS TRANSITIONS
# ============================================================

print("\n" + "=" * 65)
print("STATUS TRANSITION SUMMARY")
print("=" * 65)

transition_summary = connection.execute(f"""
    WITH ordered_records AS (

        SELECT

            SK_ID_PREV,
            MONTHS_BALANCE,
            NAME_CONTRACT_STATUS,

            LAG(NAME_CONTRACT_STATUS) OVER (

                PARTITION BY SK_ID_PREV

                ORDER BY MONTHS_BALANCE

            ) AS previous_status

        FROM read_csv_auto('{file_path}')
    )

    SELECT

        previous_status,
        NAME_CONTRACT_STATUS AS current_status,

        COUNT(*) AS number_of_transitions

    FROM ordered_records

    WHERE previous_status IS NOT NULL

      AND previous_status <> NAME_CONTRACT_STATUS

    GROUP BY
        previous_status,
        current_status

    ORDER BY number_of_transitions DESC
""").fetchdf()

print(transition_summary.to_string(index=False))


# ============================================================
# 6. SAVE REPORTS
# ============================================================

anomaly_summary.to_csv(
    report_folder / "pos_cash_anomaly_summary.csv",
    index=False
)

anomaly_examples.to_csv(
    report_folder / "pos_cash_anomaly_examples.csv",
    index=False
)

status_timelines.to_csv(
    report_folder / "pos_cash_status_timelines.csv",
    index=False
)

transition_summary.to_csv(
    report_folder / "pos_cash_status_transitions.csv",
    index=False
)


# ============================================================
# 7. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 65)
print("POS CASH ANOMALY ANALYSIS COMPLETED")
print("=" * 65)

print("\nReports saved in:")
print(report_folder)

connection.close()
