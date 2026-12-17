"""Pull every entry's picks for past Splash survivor contests. Run on Jon's own machine
(Splash blocks datacenter addresses and VPNs), logged in as himself.

usage: python data/pull_past.py              -> every contest in data/past_contests.txt
       python data/pull_past.py <contest id> ...

Asks for the Splash token (hidden, never written anywhere). Writes data/past/<contest>.json:
the contest name, its slates in order, and per entry the picks by round and the round it was
eliminated in. No usernames or entry names are kept in the output. Raw pages are cached under
data/past/.cache (not committed), so a rerun picks up where it stopped. Python 3.8+, no installs.
"""
import getpass, hashlib, json, re, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://api.splashsports.com"
PAGE = 150                      # the leaderboard refuses a larger limit
LOSS = {"lost", "loss"}
TOKEN = None


def call(url, body=None):
    headers = {
        "accept": "application/json", "authorization": f"Bearer {TOKEN}", "content-type": "application/json",
        "origin": "https://app.splashsports.com", "referer": "https://app.splashsports.com/",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/149.0.0.0 Safari/537.36",
        "x-app-platform": "web", "x-app-version": "1.259.2",
    }
    data = json.dumps(body).encode() if body is not None else None
    wait = 0.3
    for attempt in range(5):
        time.sleep(0.25)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < 4:
                time.sleep(wait)
                wait *= 2
                continue
            if e.code == 401:
                sys.exit("401: the token has expired (they last about an hour). Copy a fresh one and rerun; "
                         "it resumes from the cache.")
            if e.code == 403:
                sys.exit("403: Splash refused this address. Run from your own machine with any VPN off.")
            sys.exit(f"HTTP {e.code} from {url}")
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:   # dropped connection
            if attempt == 4:
                sys.exit(f"The connection to Splash kept dropping ({e}). Run the same command again; "
                         "it resumes from the cache.")
            time.sleep(wait * 10)
            wait *= 2


def cached(path, fetch):
    if path.exists():
        return json.loads(path.read_text())
    data = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return data


def lists_of_dicts(x):
    """Every list of objects anywhere in a payload."""
    if isinstance(x, list):
        if x and all(isinstance(i, dict) for i in x):
            yield x
        for i in x:
            yield from lists_of_dicts(i)
    elif isinstance(x, dict):
        for v in x.values():
            yield from lists_of_dicts(v)


def find_key(x, key):
    """First value stored under `key`, searching outer levels first."""
    level = [x]
    while level:
        nxt = []
        for d in level:
            if isinstance(d, dict):
                if key in d:
                    return d[key]
                nxt += list(d.values())
            elif isinstance(d, list):
                nxt += d
        level = nxt
    return None


def pull(contest):
    cache = HERE / "past" / ".cache" / contest
    record = cached(cache / "contest.json", lambda: call(f"{API}/contests-service/api/contests/{contest}"))
    # The slates are the list held under "slates". A slate's games also carry an id and a start
    # date, and there are more of them, so "the longest list" picks games (survivor-repo D314).
    def under(x, key, found):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == key and isinstance(v, list) and v and all(isinstance(i, dict) and "id" in i for i in v):
                    found.append(v)
                under(v, key, found)
        elif isinstance(x, list):
            for i in x:
                under(i, key, found)
        return found
    slates = max(under(record, "slates", []), key=len, default=None)
    if not slates:
        sys.exit(f"{contest}: no slates found in the contest record")
    slates = sorted(slates, key=lambda s: s["start_date"])
    order = {s["id"]: i for i, s in enumerate(slates)}

    ids, offset = [], 0
    while True:
        url = (f"{API}/leaderboards-service/api/contests/{contest}/slates/{slates[-1]['id']}"
               f"?limit={PAGE}&offset={offset}&followingOnly=false")
        page = cached(cache / f"board_{slates[-1]['id']}_{offset}.json", lambda: call(url))
        rows = max(lists_of_dicts(page), key=len, default=[])
        ids += [r.get("entryId") or r.get("id") for r in rows]
        if len(rows) < PAGE:
            break
        offset += PAGE
    ids = [i for i in dict.fromkeys(ids) if i]
    if not ids:
        sys.exit(f"{contest}: the leaderboard for slate {slates[-1].get('name')!r} came back empty; nothing saved")

    def picks_for(batch):
        key = hashlib.sha1(",".join(map(str, batch)).encode()).hexdigest()[:16]
        got = cached(cache / f"picks_{key}.json",
                     lambda: call(f"{API}/contests-service/api/team-picks", {"entryIds": batch}))
        got = got.get("teams", got) if isinstance(got, dict) else {}
        return {k: v for k, v in got.items() if isinstance(v, dict) and "slates" in v}

    records = {}
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        got = picks_for(batch)
        if len(got) < len(batch):              # a short reply: ask again in smaller batches
            for j in range(0, len(batch), 20):
                got.update(picks_for(batch[j:j + 20]))
        records.update(got)

    entries = []
    for eid in ids:
        rec = records.get(str(eid)) or records.get(eid)
        if rec is None:
            continue
        rounds = [[] for _ in slates]
        for sid, s in (rec.get("slates") or {}).items():
            if sid in order:
                rounds[order[sid]] = [{"team": p.get("teamAlias"), "grade": p.get("grade"),
                                       "winning": p.get("winning"), "auto": bool(p.get("isAutoPick"))}
                                      for p in (s or {}).get("picks") or []]
        # The pick's own grade decides where an entry lost. Splash's eliminatedSlateId is only a
        # fallback: survivor-repo measured it wrong for up to 14% of eliminated entries.
        def lost(ps):
            wins = [p["winning"] for p in ps if p["winning"] is not None]
            # one wrong pick loses the round, on a double-pick round too
            return any(str(p["grade"]).lower() in LOSS for p in ps) or any(w is False for w in wins)
        out = next((r for r, ps in enumerate(rounds) if ps and lost(ps)), None)
        if out is None and (rec.get("livesRemaining") == 0 or rec.get("eliminatedSlateId")):
            picked = [r for r, ps in enumerate(rounds) if ps]
            after = (picked[-1] + 1) if picked else 0          # first round with no pick: ran out or skipped
            out = after if after < len(slates) else order.get(rec.get("eliminatedSlateId"))
        entries.append({"entry_id": eid, "picks": rounds,
                        "eliminated_round": None if out is None else out + 1})

    result = {"contest": contest, "name": find_key(record, "name"),
              "slates": [{k: s.get(k) for k in ("id", "name", "abbreviation", "start_date", "end_date", "games")}
                         for s in slates],
              "entries": entries}
    (HERE / "past" / f"{contest}.json").write_text(json.dumps(result))

    # reconcile line: the check against the pool's known entries, winners and wall
    n, dead = len(entries), [e for e in entries if e["eliminated_round"]]
    alive = [sum(1 for e in entries if not e["eliminated_round"] or e["eliminated_round"] > r)
             for r in range(1, len(slates) + 1)]
    winners = alive[-1] or sum(1 for e in dead if e["eliminated_round"] == max(x["eliminated_round"] for x in dead))
    wall = sum(1 for e in dead if not e["picks"][e["eliminated_round"] - 1])
    print(f"{contest} {str(result['name'])[:40]!r}: {n} entries ({len(ids) - n} without a pick record) | "
          f"alive after each round {alive} | winners {winners} | "
          f"died with no pick {wall} ({100 * wall / max(len(dead), 1):.0f}% of the dead)")


def main():
    global TOKEN
    contests = sys.argv[1:] or (HERE / "past_contests.txt").read_text().split()
    TOKEN = getpass.getpass("Splash token (hidden): ").strip()
    TOKEN = re.sub(r"^bearer\s+", "", TOKEN, flags=re.I)
    if not re.fullmatch(r"eyJ[\w-]+\.[\w-]+\.[\w-]+", TOKEN):
        sys.exit("That isn't a token: it should start with eyJ and have two dots in it.")
    (HERE / "past").mkdir(exist_ok=True)
    for c in contests:
        pull(c)


if __name__ == "__main__":
    main()
