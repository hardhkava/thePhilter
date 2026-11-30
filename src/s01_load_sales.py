"""Step 1 - Load the 25 NYC DOF annual sales files (5 boroughs x 2020-2024),
clean them and keep residential market sales.

Output: data/interim/sales_clean.parquet and reports/tables/cleaning_log.csv
"""
import glob
import re

import numpy as np
import pandas as pd

from config import RAW, INTERIM, TABLES, RESIDENTIAL_CATS, CAT_GROUP, BOROUGH_NAME, MIN_PRICE


def read_one(path):
    head = pd.read_excel(path, header=None, nrows=15)
    header_row = head.index[head[0].astype(str).str.strip().str.upper() == "BOROUGH"][0]
    df = pd.read_excel(path, header=header_row)
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]
    return df


def main():
    log = []
    files = sorted(glob.glob(str(RAW / "20*_*.xlsx")))
    df = pd.concat([read_one(f) for f in files], ignore_index=True)
    df = df.dropna(subset=["SALE PRICE", "BOROUGH"])
    log.append(("All rows in 25 files", len(df)))

    df = df.rename(columns={
        "BOROUGH": "borough", "NEIGHBORHOOD": "neighborhood",
        "BUILDING CLASS CATEGORY": "bcc", "TAX CLASS AT PRESENT": "tax_class_present",
        "BLOCK": "block", "LOT": "lot", "BUILDING CLASS AT PRESENT": "bldg_class_present",
        "ADDRESS": "address", "APARTMENT NUMBER": "apt", "ZIP CODE": "zip",
        "RESIDENTIAL UNITS": "res_units", "COMMERCIAL UNITS": "comm_units",
        "TOTAL UNITS": "total_units", "LAND SQUARE FEET": "land_sqft",
        "GROSS SQUARE FEET": "gross_sqft", "YEAR BUILT": "year_built",
        "TAX CLASS AT TIME OF SALE": "tax_class", "BUILDING CLASS AT TIME OF SALE": "bldg_class",
        "SALE PRICE": "price", "SALE DATE": "sale_date",
    })
    df = df.drop(columns=["EASE-MENT"], errors="ignore")

    # --- types ---
    df["borough"] = df["borough"].astype(int)
    df["block"] = df["block"].astype(int)
    df["lot"] = df["lot"].astype(int)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    for c in ["price", "res_units", "comm_units", "total_units", "land_sqft", "gross_sqft", "year_built", "zip"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["neighborhood", "bcc", "address", "apt", "bldg_class", "tax_class_present", "bldg_class_present"]:
        df[c] = df[c].astype("string").str.strip().str.upper()
    df["tax_class"] = df["tax_class"].astype(str).str.strip()
    df["bcc_code"] = df["bcc"].str[:2]

    # --- keep residential categories ---
    df = df[df["bcc_code"].isin(RESIDENTIAL_CATS)].copy()
    log.append(("Residential categories (01-04, 09, 10, 12, 13, 15, 17)", len(df)))

    # --- non-market transfers ---
    df = df[df["price"] > MIN_PRICE]
    log.append((f"Price > ${MIN_PRICE:,} (drops $0 deeds / family transfers)", len(df)))

    # --- exact duplicate records ---
    key = ["borough", "block", "lot", "apt", "sale_date", "price"]
    df = df.drop_duplicates(subset=key)
    log.append(("Exact duplicate records removed", len(df)))

    # --- package (multi-lot) sales: one price recorded on several lots ---
    grp = df.groupby(["borough", "block", "sale_date", "price"])["lot"].transform("size")
    df = df[grp == 1]
    log.append(("Package sales removed (same price+date on >1 lot in a block)", len(df)))

    # --- implausible values -> NaN (do not delete the sale) ---
    df.loc[(df["gross_sqft"] <= 0) | (df["gross_sqft"] < 200), "gross_sqft"] = np.nan
    df.loc[df["land_sqft"] <= 0, "land_sqft"] = np.nan
    df.loc[(df["year_built"] < 1800) | (df["year_built"] > 2025), "year_built"] = np.nan
    df.loc[df["zip"] <= 0, "zip"] = np.nan
    # Condo/co-op unit rows report building-level unit counts inconsistently; 0 means unknown
    for c in ["res_units", "total_units"]:
        df.loc[df[c] <= 0, c] = np.nan

    df["cat_group"] = df["bcc_code"].map(CAT_GROUP)
    df["borough_name"] = df["borough"].map(BOROUGH_NAME)
    df["sale_year"] = df["sale_date"].dt.year
    df["bbl"] = (df["borough"] * 1_000_000_000 + df["block"] * 10_000 + df["lot"]).astype("int64")
    df["street_address"] = df["address"].str.split(",").str[0].str.strip()
    # Co-op (and some condo) rows carry the apartment in the address: "7 WEST 96TH STREET, 17D"
    apt_from_addr = df["address"].str.split(",", n=1).str[1].str.strip()
    df["apt"] = df["apt"].fillna(apt_from_addr.where(apt_from_addr.str.len() > 0))
    # Unit identifier: BBL + apartment (co-op units share the building BBL)
    df["unit_id"] = df["bbl"].astype(str) + "|" + df["apt"].fillna("").str.replace(" ", "")

    df = df.sort_values("sale_date").reset_index(drop=True)
    df.to_parquet(INTERIM / "sales_clean.parquet", index=False)
    pd.DataFrame(log, columns=["step", "rows_remaining"]).to_csv(TABLES / "cleaning_log.csv", index=False)
    for s, n in log:
        print(f"{n:>9,}  {s}")


if __name__ == "__main__":
    main()
