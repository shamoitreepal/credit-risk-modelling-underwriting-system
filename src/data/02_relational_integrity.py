
from pathlib import Path
import duckdb
import pandas as pd


# ==================================================
# 1. PROJECT PATHS
# ==================================================

project_folder = Path(__file__).resolve().parents[2]

data_folder = project_folder / "data" / "raw" / "home_credit"
report_folder = project_folder / "reports"

report_folder.mkdir(exist_ok=True)


# ==================================================
# 2. CONNECT TO DUCKDB
# ==================================================

connection = duckdb.connect()


# ==================================================
# 3. DEFINE FILE LOCATIONS
# ==================================================

def get_csv_path(file_name):

    file_path = data_folder / file_name

    # Convert Windows path into SQL-friendly path
    return file_path.as_posix().replace("'", "''")


application_train = get_csv_path("application_train.csv")
application_test = get_csv_path("application_test.csv")
bureau = get_csv_path("bureau.csv")
bureau_balance = get_csv_path("bureau_balance.csv")
previous_application = get_csv_path("previous_application.csv")
pos_cash = get_csv_path("POS_CASH_balance.csv")
installments = get_csv_path("installments_payments.csv")
credit_card = get_csv_path("credit_card_balance.csv")


# ==================================================
# 4. DEFINE RELATIONSHIP CHECKS
# ==================================================

# Each check counts child records that cannot
# find a matching record in the parent dataset.

checks = [

    {
        "relationship": "Bureau to Application",
        "description": "Check whether bureau records belong to known applicants",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{bureau}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM (
                    SELECT SK_ID_CURR FROM read_csv_auto('{application_train}')
                    UNION
                    SELECT SK_ID_CURR FROM read_csv_auto('{application_test}')
                ) AS parent
                WHERE parent.SK_ID_CURR = child.SK_ID_CURR
            )
        """
    },

    {
        "relationship": "Bureau Balance to Bureau",
        "description": "Check whether monthly bureau records have a bureau record",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{bureau_balance}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM read_csv_auto('{bureau}') AS parent
                WHERE parent.SK_ID_BUREAU = child.SK_ID_BUREAU
            )
        """
    },

    {
        "relationship": "Previous Application to Application",
        "description": "Check whether previous applications belong to known applicants",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{previous_application}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM (
                    SELECT SK_ID_CURR FROM read_csv_auto('{application_train}')
                    UNION
                    SELECT SK_ID_CURR FROM read_csv_auto('{application_test}')
                ) AS parent
                WHERE parent.SK_ID_CURR = child.SK_ID_CURR
            )
        """
    },

    {
        "relationship": "POS Cash to Previous Application",
        "description": "Check whether POS records have a previous application",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{pos_cash}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM read_csv_auto('{previous_application}') AS parent
                WHERE parent.SK_ID_PREV = child.SK_ID_PREV
            )
        """
    },

    {
        "relationship": "Instalments to Previous Application",
        "description": "Check whether instalment records have a previous application",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{installments}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM read_csv_auto('{previous_application}') AS parent
                WHERE parent.SK_ID_PREV = child.SK_ID_PREV
            )
        """
    },

    {
        "relationship": "Credit Card to Previous Application",
        "description": "Check whether credit card records have a previous application",
        "query": f"""
            SELECT COUNT(*)
            FROM read_csv_auto('{credit_card}') AS child
            WHERE NOT EXISTS (
                SELECT 1
                FROM read_csv_auto('{previous_application}') AS parent
                WHERE parent.SK_ID_PREV = child.SK_ID_PREV
            )
        """
    }
]


# ==================================================
# 5. EXECUTE RELATIONSHIP CHECKS
# ==================================================

results = []

print("RELATIONAL INTEGRITY AUDIT")
print("-" * 60)

for check in checks:

    relationship = check["relationship"]

    print("\nChecking:", relationship)

    orphan_count = connection.execute(
        check["query"]
    ).fetchone()[0]

    results.append({
        "Relationship": relationship,
        "Unmatched_Records": orphan_count
    })

    print("Unmatched records:", f"{orphan_count:,}")


# ==================================================
# 6. SAVE RESULTS
# ==================================================

results_table = pd.DataFrame(results)

output_file = report_folder / "relational_integrity_report.csv"

results_table.to_csv(output_file, index=False)


# ==================================================
# 7. DISPLAY FINAL REPORT
# ==================================================

print("\n" + "=" * 60)
print("RELATIONAL INTEGRITY REPORT")
print("=" * 60)

print(results_table.to_string(index=False))

print("\nReport saved to:", output_file)

connection.close()
