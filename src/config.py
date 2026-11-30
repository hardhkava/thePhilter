"""Central configuration: paths, constants and split boundaries used by every script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXT = ROOT / "data" / "external"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
TABLES = REPORTS / "tables"

for _p in (INTERIM, PROCESSED, MODELS, FIGS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

PLUTO_CSV = RAW / "Primary_Land_Use_Tax_Lot_Output_(PLUTO)_20261127.csv"
SUBWAY_CSV = RAW / "MTA_Subway_Stations_20261127.csv"
MORTGAGE_CSV = RAW / "MORTGAGE30US.csv"

RANDOM_STATE = 42

# Residential building-class categories kept (owner-occupier style homes).
# 01-03: 1-3 family houses, 04: tax-class-1 condos, 09/10: co-op apartments,
# 12/13/15: condo apartments, 17: condo co-ops.
# Excluded: 07/08/14 (whole rental buildings priced on rental income),
# all commercial, parking, storage and vacant land categories.
RESIDENTIAL_CATS = ["01", "02", "03", "04", "09", "10", "12", "13", "15", "17"]

CAT_GROUP = {
    "01": "1-3 Family", "02": "1-3 Family", "03": "1-3 Family",
    "04": "Condo", "12": "Condo", "13": "Condo", "15": "Condo", "17": "Condo",
    "09": "Co-op", "10": "Co-op",
}

BOROUGH_NAME = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
BOROUGH_FIPS = {1: "061", 2: "005", 3: "047", 4: "081", 5: "085"}

MIN_PRICE = 10_000  # below this: deed transfers / non-market sales

# Chronological split (hedonic model, evaluated on a later period)
TRAIN_YEARS = [2020, 2021, 2022]
VAL_YEARS = [2023]
TEST_YEARS = [2024]

# Reference points for "distance to centre"
MIDTOWN = (40.7527, -73.9772)   # Grand Central
DOWNTOWN = (40.7069, -74.0113)  # Wall Street

TARGET = "log_price"
