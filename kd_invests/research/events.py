"""Import manually reviewed, attributable news events."""

import csv
from datetime import date
from urllib.parse import urlparse


def load_events(path: str, valid_isins: set[str], as_of: date) -> dict[str, list[dict]]:
    events: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        expected = {"isin", "date", "sentiment", "headline", "url"}
        if not reader.fieldnames or not expected <= set(reader.fieldnames):
            raise ValueError(f"Events CSV must contain columns: {', '.join(sorted(expected))}.")
        for line, row in enumerate(reader, 2):
            isin = (row["isin"] or "").strip().upper()
            try:
                published = date.fromisoformat((row["date"] or "").strip())
                sentiment = int(row["sentiment"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid event date or sentiment on line {line}.") from exc
            headline, url = (row["headline"] or "").strip(), (row["url"] or "").strip()
            parsed = urlparse(url)
            if (isin not in valid_isins or published > as_of or sentiment not in (-1, 0, 1)
                    or not headline or parsed.scheme not in ("http", "https") or not parsed.netloc):
                raise ValueError(f"Invalid ISIN, future date, sentiment, headline or URL on event line {line}.")
            events.setdefault(isin, []).append(
                {"date": published.isoformat(), "sentiment": sentiment, "headline": headline, "url": url}
            )
    return events
