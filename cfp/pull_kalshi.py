"""Pull Kalshi prices for the 12 CFP teams and bank them as one CSV.

Markets: the four first-round games, plus the round-advance futures
(make the quarterfinal / semifinal / final, win the title).
Public endpoints, no login. One row per (market, team): yes bid/ask in dollars.

usage: python cfp/pull_kalshi.py      -> cfp/data/kalshi_<UTC time>.csv
"""
import csv, json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
FUTURES = {"qf": "KXNCAAFQF-27", "sf": "KXNCAAFSF-27", "final": "KXNCAAFFINALIST-27", "champ": "KXNCAAF-27"}
GAMES = ["KXNCAAFGAME-26DEC18INDBYU", "KXNCAAFGAME-26DEC19IOWATENN",
         "KXNCAAFGAME-26DEC19BSUTEX", "KXNCAAFGAME-26DEC19TTUMIA"]
HERE = Path(__file__).resolve().parent


def markets(event):
    url = f"{KALSHI}/markets?event_ticker={event}&limit=200"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())["markets"]
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))  # Kalshi rate-limits bursts


def main():
    teams = {r["team"] for r in csv.DictReader(open(HERE / "bracket.csv"))}
    rows = []
    for kind, event in [*FUTURES.items(), *[("game", g) for g in GAMES]]:
        for m in markets(event):
            if m["yes_sub_title"] not in teams:
                continue
            rows.append({"market": kind, "event": event, "team": m["yes_sub_title"],
                         "bid": float(m["yes_bid_dollars"]), "ask": float(m["yes_ask_dollars"]),
                         "last": float(m["last_price_dollars"]), "status": m["status"], "result": m["result"]})
        time.sleep(1.5)
    out = HERE / "data" / f"kalshi_{datetime.now(timezone.utc):%Y-%m-%dT%H%MZ}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
