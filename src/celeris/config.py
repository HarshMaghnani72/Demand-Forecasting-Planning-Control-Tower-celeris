"""Central configuration: paths, constants, canonical label maps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw" / "student_data"
OUT = ROOT / "outputs"
CLEAN = OUT / "clean"
ANOM = OUT / "anomalies"
FCST = OUT / "forecast"

HIST_START, HIST_END = "2019-01", "2026-10"
FCST_START, FCST_END = "2026-11", "2028-05"
HORIZON = 19

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
REGION_MAP = {
    "NORTHAMERICA": "North America", "NAMERICA": "North America",
    "EUROPE": "Europe", "EU": "Europe",
    "ASIAPACIFIC": "Asia Pacific", "APAC": "Asia Pacific",
    "INDIA": "India",
    "LATINAMERICA": "Latin America", "LATAM": "Latin America",
    "MIDDLEEASTAFRICA": "Middle East & Africa", "MIDDLEEASTANDAFRICA": "Middle East & Africa", "MEA": "Middle East & Africa",
}
CHANNEL_MAP = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "export": "Export",
}
FAMILY_CODE = {
    "BSS": "Brake & Safety Systems", "CSS": "Chassis & Structural", "ELA": "Electrical Assemblies",
    "HYD": "Hydraulic Systems", "PMP": "Precision Machined Parts", "PTC": "Powertrain Components",
    "THM": "Thermal Management",
}
DATE_FORMATS = ["%Y-%m", "%Y-%m-%d", "%Y/%m", "%b %Y", "%b-%Y", "%m-%Y", "%m/%Y"]
EUR_TO_USD = 1 / 0.89          # observed currency slip: prices keyed in EUR (ratio 0.89 to reference)
SURCHARGE_MONTHS = [f"2022-{m:02d}" for m in range(7, 13)]   # EV-027 6% raw-material surcharge
