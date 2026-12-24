"""Local, resumable research cache; never reads or writes the trading ledger."""

import json
from pathlib import Path
import sqlite3


class Store:
    def __init__(self, path: str):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(target)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS companies (
                isin TEXT PRIMARY KEY, listing TEXT NOT NULL, active INTEGER NOT NULL,
                result TEXT, scanned_at TEXT
            );
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        """)

    def close(self):
        self.db.close()

    def replace_universe(self, companies: list[dict], issues: list[str], timestamp: str):
        if not companies:
            raise ValueError("Refusing to replace the universe with an empty list.")
        with self.db:
            self.db.execute("UPDATE companies SET active = 0")
            for company in companies:
                previous = self.db.execute("SELECT listing FROM companies WHERE isin=?", (company["isin"],)).fetchone()
                old = json.loads(previous["listing"]) if previous else {}
                changed = any(old.get(key) != company[key] for key in ("nse", "bse", "bse_code")) if old else False
                self.db.execute(
                    """INSERT INTO companies(isin, listing, active) VALUES (?, ?, 1)
                       ON CONFLICT(isin) DO UPDATE SET listing=excluded.listing, active=1""",
                    (company["isin"], json.dumps(company, allow_nan=False)),
                )
                if changed:
                    self.db.execute("UPDATE companies SET result=NULL, scanned_at=NULL WHERE isin=?", (company["isin"],))
            for key, value in (("universe_updated_utc", timestamp), ("universe_issues", json.dumps(issues))):
                self.db.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (key, value))

    def rows(self):
        result = []
        for row in self.db.execute("SELECT * FROM companies WHERE active=1 ORDER BY isin"):
            result.append({**json.loads(row["listing"]), "result": json.loads(row["result"]) if row["result"] else None,
                           "scanned_at": row["scanned_at"]})
        return result

    def metadata(self):
        return dict(self.db.execute("SELECT key, value FROM metadata"))

    def save(self, isin: str, result: dict, timestamp: str):
        with self.db:
            cursor = self.db.execute("UPDATE companies SET result=?, scanned_at=? WHERE isin=? AND active=1",
                                     (json.dumps(result, allow_nan=False), timestamp, isin))
            if cursor.rowcount != 1:
                raise ValueError(f"Unknown active ISIN: {isin}")


def select_company(rows: list[dict], query: str) -> dict:
    value = query.strip().upper()
    matches = [row for row in rows if value in {
        row["isin"], row["nse"].upper(), row["bse"].upper(), row["bse_code"],
        f"{row['nse'].upper()}.NS" if row["nse"] else "",
        f"{row['bse'].upper()}.BO" if row["bse"] else "",
    }]
    if len(matches) != 1:
        raise ValueError(f"Company {query!r} matched {len(matches)} securities; use its ISIN.")
    return matches[0]
