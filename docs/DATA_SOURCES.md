# Data sources

| # | Dataset | Publisher | Granularity / period | How it is joined | Licence / caveats |
|---|---|---|---|---|---|
| 1 | **NYC Annual Sales (Rolling Sales)**, 5 boroughs × 2020-2024 (25 xlsx) | NYC Dept. of Finance | one row per recorded sale | primary table | Public (NYC Open Data terms). Includes $0 and non-market transfers, package sales, and condo/co-op rows without sqft |
| 2 | **PLUTO** (Primary Land Use Tax Lot Output) | NYC Dept. of City Planning | one row per tax lot (858k), 2026 snapshot | BBL (borough-block-lot). Condo units go via address-in-block or the condo billing lot. 95.6% of sales match a lot, the rest get the block centroid | Public. Snapshot is current, so assessed values are dropped (leakage) and physical fields may post-date a sale for redeveloped lots |
| 3 | **MTA Subway Stations** | MTA | 496 stations with coordinates | nearest-neighbour distance, counts within 800 m | Public |
| 4 | **Parks Properties** (`enfh-gkve`) | NYC Parks | 2,061 park polygons | distance to nearest park boundary, to parks ≥20 acres, park acres within 1 km | Public |
| 5 | **School Point Locations** (`wg9x-4ke6`), FY2020 | NYC DOE | 2,190 schools | nearest distance, count within 1 km | Public |
| 6 | **NYPD Complaint Data Historic** (`qgea-i56i`), year 2019 | NYPD | aggregated per precinct × offence level | precinct (from PLUTO), per 1,000 residential units | Public. Pre-period year, so no look-ahead |
| 7 | **ACS 2015-2019 5-year**, tables B19013, B01003, B01002, B25077, B25064, B25002, B15003, B25003, B17001 | US Census Bureau | census tract (2010 tracts) | tract from PLUTO `census tract 2010` + county FIPS | Public. Released Dec 2020; survey estimates carry margins of error |
| 7b | **Property Valuation & Assessment Data** (`8y4t-faws`), tax year 2023, condo unit lots | NYC Dept. of Finance | one row per condo unit (278k with floor area) | unit BBL = sale BBL. Gives floor area for 82.4% of condo sales, and unit class (parking/storage lots removed) | Public. Only physical fields used; assessed/market values ignored (leakage) |
| 8 | **MORTGAGE30US**: 30-yr fixed mortgage rate | Freddie Mac via FRED | weekly | as-of join, available 1 week after the reference date | Public |
| 9 | **ATNHPIUS35614Q**: FHFA HPI, NY-Jersey City-White Plains | FHFA via FRED | quarterly | as-of join, +5 months (publication lag) | Public |
| 10 | **NEWY636UR**: NYC unemployment rate | BLS via FRED | monthly | as-of join, +2 months | Public |
| 11 | **CPIAUCSL**: US CPI | BLS via FRED | monthly | as-of join, +2 months | Public |

Download URLs:
* Sales: https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page
* PLUTO: https://data.cityofnewyork.us/City-Government/Primary-Land-Use-Tax-Lot-Output-PLUTO-/64uk-42ks
* Subway: https://data.ny.gov/Transportation/MTA-Subway-Stations/39hk-dx4f
* Parks: `https://data.cityofnewyork.us/resource/enfh-gkve.geojson?$limit=50000`
* Schools: `https://data.cityofnewyork.us/resource/wg9x-4ke6.csv?$limit=50000`
* NYPD 2019 by precinct: `https://data.cityofnewyork.us/resource/qgea-i56i.csv?$select=addr_pct_cd,law_cat_cd,count(*)&$where=cmplnt_fr_dt between '2019-01-01T00:00:00' and '2019-12-31T23:59:59'&$group=addr_pct_cd,law_cat_cd`
* ACS: `https://www2.census.gov/programs-surveys/acs/summary_file/2019/prototype/5YRData/acsdt5y2019-<table>.dat` (filtered to NYC tracts `1400000US360{05,47,61,81,85}`)
* FRED: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>`
* Condo unit sizes (6 pages of 50,000, `$offset` = 0 … 250000): `https://data.cityofnewyork.us/resource/8y4t-faws.csv?$select=parid,bldg_class,gross_sqft,residential_area_gross,units,bld_story,yrbuilt&$where=year='2023' and period='3' and lot>1000 and lot<7500 and gross_sqft>0&$order=parid&$limit=50000&$offset=0` → concatenate into `data/external/dof_condo_units_2023.csv`

## Sampling
We use **all** residential market sales, with no subsampling, so every region, price segment, property type and
year keeps its natural share. Computation stays manageable: the full pipeline runs in about an hour on a laptop.
