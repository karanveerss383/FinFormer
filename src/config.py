from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "data"
RAW_DIR = DATA_DIR / "raw"
EXTRACTED_DIR = DATA_DIR / "extracted"
CSV_DIR = DATA_DIR / "csv"

SEC_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/"
USER_AGENT = "Karanveer karanveerss821@gmail.com"
