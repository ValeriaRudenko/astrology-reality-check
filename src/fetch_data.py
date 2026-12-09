"""Fetch marriage records with birth dates and end dates from Wikidata via SPARQL."""

from pathlib import Path
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "marriages.csv"

SPARQL_URL = "https://query.wikidata.org/sparql"

# Query up to 15,000 distinct spouse pairs (P26) where both partners have a date of birth (P569).
# P582 (end time) is optional and captures marriage termination (divorce or death of a spouse).
# STR(?p1) < STR(?p2) prevents duplicate symmetric pairs (A-B and B-A).
QUERY = """
SELECT ?p1 ?p2 ?dob1 ?dob2 ?end_date WHERE {
  ?p1 p:P26 ?stmt .
  ?stmt ps:P26 ?p2 .
  ?p1 wdt:P569 ?dob1 .
  ?p2 wdt:P569 ?dob2 .
  OPTIONAL { ?stmt pq:P582 ?end_date . }
  FILTER(STR(?p1) < STR(?p2))
}
LIMIT 15000
"""


def fetch_marriages(output_path: Path | str = DEFAULT_OUTPUT_PATH) -> pd.DataFrame:
    """Query Wikidata SPARQL endpoint and save deduplicated marriage records to CSV."""
    headers = {
        "User-Agent": "AstrologyMarriageCompatibility/1.0 (research script)",
        "Accept": "application/sparql-results+json",
    }
    response = requests.get(
        SPARQL_URL,
        params={"query": QUERY, "format": "json"},
        headers=headers,
        timeout=120,
    )
    response.raise_for_status()
    data = response.json()

    rows = [
        {
            "p1": item["p1"]["value"].rsplit("/", 1)[-1],
            "p2": item["p2"]["value"].rsplit("/", 1)[-1],
            "dob1": item["dob1"]["value"],
            "dob2": item["dob2"]["value"],
            "end_date": item["end_date"]["value"] if "end_date" in item else None,
        }
        for item in data["results"]["bindings"]
    ]

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["p1", "p2"]).reset_index(drop=True)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Shape: {df.shape}")
    print(df.head(3))
    return df


if __name__ == "__main__":
    fetch_marriages()
