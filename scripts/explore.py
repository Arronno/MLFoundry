"""Profile the original Telco CSV without modifying it."""

import pandas as pd


def main():
    customers = pd.read_csv("data/telco.csv")
    customers.info()
    print("Duplicate customer IDs:", customers["customerID"].duplicated().sum())

    # Whitespace-only charges survive CSV parsing and escape the usual null check.
    charges = customers["TotalCharges"]
    blank = charges.str.strip().eq("")
    print("Null charges:", charges.isna().sum())
    print("Blank charges:", blank.sum())
    print("Tenure for customers with blank charges:")
    print(customers.loc[blank, "tenure"].value_counts())

    # Compare customer tenure and monthly charges across churn groups.
    print(customers["Churn"].value_counts())
    print(customers["Churn"].value_counts(normalize=True) * 100)
    print(customers.groupby("Churn")[["MonthlyCharges", "tenure"]].mean())


if __name__ == "__main__":
    main()
