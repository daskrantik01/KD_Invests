"""Build a current exchange universe, deduplicating securities by ISIN."""

import csv
from io import StringIO
import re

import requests

NSE_MAIN = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_SME = "https://archives.nseindia.com/emerge/corporates/content/SME_EQUITY_L.csv"
BSE = "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/"}
ISIN = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


class UniverseError(ValueError):
    pass


def _nse_rows(text: str) -> list[dict]:
    reader = csv.DictReader(StringIO(text), skipinitialspace=True)
    if not reader.fieldnames:
        raise UniverseError("Unexpected NSE securities list format.")
    reader.fieldnames = [name.strip().replace("_", " ") for name in reader.fieldnames]
    if not {"SYMBOL", "NAME OF COMPANY", "SERIES", "ISIN NUMBER"} <= set(reader.fieldnames):
        raise UniverseError("Unexpected NSE securities list format.")
    return list(reader)


def fetch_universe() -> tuple[list[dict], list[str]]:
    session = requests.Session()
    session.headers.update(HEADERS)
    main = session.get(NSE_MAIN, timeout=60)
    sme = session.get(NSE_SME, timeout=60)
    bse = session.get(BSE, params={"Group": "", "Scripcode": "", "industry": "",
                                  "segment": "Equity", "status": "Active"}, timeout=60)
    for response in (main, sme, bse):
        response.raise_for_status()
    main_rows, sme_rows = _nse_rows(main.text), _nse_rows(sme.text)
    bse_rows = bse.json()
    if not main_rows or not sme_rows or not isinstance(bse_rows, list) or not bse_rows:
        raise UniverseError("An exchange returned an empty or invalid securities list; not replacing the universe.")
    if not isinstance(bse_rows[0], dict) or not {"Status", "Segment", "ISIN_NUMBER", "scrip_id", "SCRIP_CD"} <= set(bse_rows[0]):
        raise UniverseError("Unexpected BSE securities list format.")

    companies: dict[str, dict] = {}
    issues = []
    for row in main_rows + sme_rows:
        symbol = (row.get("SYMBOL") or "").strip()
        isin = (row.get("ISIN NUMBER") or "").strip().upper()
        series = (row.get("SERIES") or "").strip()
        if not symbol and not isin:
            continue
        if symbol.endswith(("-RE", "-RR", "-PP")):
            issues.append(f"NSE non-ordinary security excluded: {symbol}")
            continue
        if not ISIN.fullmatch(isin) or not symbol:
            issues.append(f"NSE row excluded: symbol={symbol!r}, ISIN={isin!r}")
            continue
        item = companies.setdefault(isin, {"isin": isin, "name": "", "nse": "", "nse_series": "",
                                            "bse": "", "bse_code": "", "bse_group": ""})
        if item["nse"] and item["nse"] != symbol:
            issues.append(f"{isin}: multiple NSE symbols; kept {item['nse']}, excluded {symbol}")
            continue
        item.update(name=(row.get("NAME OF COMPANY") or "").strip(), nse=symbol, nse_series=series)

    nse_count = len(companies)
    if not nse_count:
        raise UniverseError("NSE returned no valid securities.")
    valid_bse = 0
    for row in bse_rows:
        if not isinstance(row, dict):
            raise UniverseError("Unexpected BSE securities list format.")
        if row.get("Status") != "Active" or row.get("Segment") != "Equity":
            continue
        isin = str(row.get("ISIN_NUMBER") or "").strip().upper()
        symbol = str(row.get("scrip_id") or "").strip()
        code = str(row.get("SCRIP_CD") or "").strip()
        if not ISIN.fullmatch(isin) or not symbol or not code:
            issues.append(f"BSE row excluded: code={code!r}, symbol={symbol!r}, ISIN={isin!r}")
            continue
        valid_bse += 1
        item = companies.setdefault(isin, {"isin": isin, "name": "", "nse": "", "nse_series": "",
                                            "bse": "", "bse_code": "", "bse_group": ""})
        if item["bse"] and item["bse_code"] != code:
            issues.append(f"{isin}: multiple BSE codes; kept {item['bse_code']}, excluded {code}")
            continue
        item.update(bse=symbol, bse_code=code, bse_group=str(row.get("GROUP") or ""))
        if not item["name"]:
            item["name"] = str(row.get("Issuer_Name") or row.get("Scrip_Name") or "").strip()
    if not valid_bse:
        raise UniverseError("BSE returned no valid active equities.")
    return sorted(companies.values(), key=lambda x: x["isin"]), issues
