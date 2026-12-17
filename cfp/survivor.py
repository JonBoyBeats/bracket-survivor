"""CFP bracket survivor: Kalshi odds -> every bracket outcome -> field model -> path EVs.

Contest (Splash, Kelly's $500K CFP Survivor): First Round pick 2, Quarterfinals pick 2,
Semifinal pick 1, Final pick 1. A team can be used once. Winner-take-all: the survivors of
the last slate that anyone survived split the prize equally (so if everyone left dies in the
same slate, they split). Running out of unused live teams = eliminated in that slate.

usage: python cfp/survivor.py [cfp/data/kalshi_<time>.csv] [--field N] [--prize D]
       (no file = newest in cfp/data). Writes cfp/reports/<time>_plan.md and prints it.
"""
import argparse, csv, itertools, math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent
FEE = 150.0

# ---------------------------------------------------------------- bracket
# Teams are numbered seed-1 (0 = 1 seed ... 11 = 12 seed). No reseeding.
R1_GAMES = [(4, 11), (5, 10), (6, 9), (7, 8)]          # host (higher seed) first
# Quarterfinal k: bye team k against the winner of first-round game 3-k (1 v 8/9, 2 v 7/10, ...)
# Semifinal 0: winners of quarterfinals 0 and 3.  Semifinal 1: winners of quarterfinals 1 and 2.


def load_bracket():
    rows = sorted(csv.DictReader(open(HERE / "bracket.csv")), key=lambda r: int(r["seed"]))
    return [r["team"] for r in rows], [r["abbr"] for r in rows]


def win_prob(s, h, a, b, host_edge=False):
    """Chance team a beats team b. host_edge: a is hosting a first-round game."""
    return 1.0 / (1.0 + math.exp(-(s[a] - s[b] + (h if host_edge else 0.0))))


class Bracket:
    """All 2,048 outcomes. Leaf index = (r, q, s, f): bit set = first-listed team won."""

    def __init__(self, s, h):
        self.P = np.zeros((16, 16, 4, 2))
        self.w1, self.w2, self.w3, self.qf, self.sf = {}, {}, {}, {}, {}
        self.p_r, self.p_q, self.p_s, self.p_f = {}, {}, {}, {}   # per-game win chance of each team at a node
        for r in range(16):
            pr, w1, pg = 1.0, [], {}
            for i, (a, b) in enumerate(R1_GAMES):
                p = win_prob(s, h, a, b, True)
                pg[a], pg[b] = p, 1 - p
                w1.append(a if r >> i & 1 else b)
                pr *= p if r >> i & 1 else 1 - p
            self.w1[r], self.p_r = tuple(w1), pg
            games = [(k, w1[3 - k]) for k in range(4)]
            self.qf[r] = games
            self.p_q[r] = {}
            for a, b in games:
                p = win_prob(s, h, a, b)
                self.p_q[r][a], self.p_q[r][b] = p, 1 - p
            for q in range(16):
                w2 = tuple(a if q >> k & 1 else b for k, (a, b) in enumerate(games))
                pq = math.prod(self.p_q[r][t] for t in w2)
                self.w2[r, q] = w2
                sfg = [(w2[0], w2[3]), (w2[1], w2[2])]
                self.sf[r, q] = sfg
                self.p_s[r, q] = {}
                for a, b in sfg:
                    p = win_prob(s, h, a, b)
                    self.p_s[r, q][a], self.p_s[r, q][b] = p, 1 - p
                for sx in range(4):
                    w3 = tuple(a if sx >> j & 1 else b for j, (a, b) in enumerate(sfg))
                    ps = math.prod(self.p_s[r, q][t] for t in w3)
                    self.w3[r, q, sx] = w3
                    p = win_prob(s, h, w3[0], w3[1])
                    self.p_f[r, q, sx] = {w3[0]: p, w3[1]: 1 - p}
                    self.P[r, q, sx, 1] = pr * pq * ps * p
                    self.P[r, q, sx, 0] = pr * pq * ps * (1 - p)

    def advance(self):
        """Per team: chance to make the QF, SF, final, and win the title."""
        out = np.zeros((12, 4))
        for r in range(16):
            for t in list(range(4)) + list(self.w1[r]):
                out[t, 0] += self.P[r].sum()
            for q in range(16):
                for t in self.w2[r, q]:
                    out[t, 1] += self.P[r, q].sum()
                for sx in range(4):
                    for t in self.w3[r, q, sx]:
                        out[t, 2] += self.P[r, q, sx].sum()
                    out[self.w3[r, q, sx][0], 3] += self.P[r, q, sx, 1]
                    out[self.w3[r, q, sx][1], 3] += self.P[r, q, sx, 0]
        return out


# ---------------------------------------------------------------- Kalshi -> strengths
def load_kalshi(path, teams):
    """No-vig market chances. Returns {(market, team index): chance} from bid/ask mids."""
    idx = {t: i for i, t in enumerate(teams)}
    mids = {}
    for r in csv.DictReader(open(path)):
        if r["status"] != "active":
            continue                       # settled (the byes' make-the-QF markets)
        mids[r["market"], idx[r["team"]], r["event"]] = (float(r["bid"]) + float(r["ask"])) / 2
    obs = {}
    for market, total in [("sf", 4), ("final", 2), ("champ", 1)]:
        m = {k[1]: v for k, v in mids.items() if k[0] == market}
        scale = total / sum(m.values())
        obs.update({(market, t): v * scale for t, v in m.items()})
    for market in ["qf", "game"]:          # two sides of one game sum to 1
        for a, b in R1_GAMES:
            m = {t: v for k, v in mids.items() if k[0] == market and k[1] in (a, b) for t in [k[1]]}
            if len(m) == 2:
                obs[market, a], obs[market, b] = m[a] / (m[a] + m[b]), m[b] / (m[a] + m[b])
    return obs


def fit_strengths(obs):
    """One strength per team + one first-round host edge, least squares on every market."""
    col = {"qf": 0, "sf": 1, "final": 2, "champ": 3}

    def model(x):
        br = Bracket(x[:12], x[12])
        adv = br.advance()
        return {**{(m, t): adv[t, c] for m, c in col.items() for t in range(12)},
                **{("game", t): br.p_r[t] for t in range(4, 12)}}

    keys = sorted(obs)
    res = least_squares(lambda x: [model(x)[k] - obs[k] for k in keys] + [0.01 * x[:12].sum()],
                        np.zeros(13), xtol=1e-5, ftol=1e-7)
    return res.x[:12], res.x[12], model(res.x)


# ---------------------------------------------------------------- one entry's best plan
class Plan:
    """Best continuation for one entry from every state, by backward induction.

    MP[d] (shape 16,16,4,2) = chance of each outcome x what the entry is worth there if it
    survives exactly d slates. Values are sums over outcomes (not conditional averages)."""

    def __init__(self, br, MP):
        self.br, self.L = br, MP[4]
        self.D0, self.D1, self.D2, self.D3 = MP[0].sum((1, 2, 3)), MP[1].sum((2, 3)), MP[2].sum(3), MP[3]
        self.m3, self.m2, self.m1 = {}, {}, {}

    def final(self, r, q, sx, used):
        a, b = self.br.w3[r, q, sx]
        key = (r, q, sx, a in used, b in used)
        if key not in self.m3:
            L, D = self.L[r, q, sx], self.D3[r, q, sx]
            opts = []
            if a not in used:
                opts.append((a, L[1] + D[0]))
            if b not in used:
                opts.append((b, L[0] + D[1]))
            self.m3[key] = (opts, D.sum())
        return self.m3[key]

    def semi(self, r, q, used):
        sfg = self.br.sf[r, q]
        live = [t for g in sfg for t in g]
        key = (r, q, tuple(t in used for t in live))
        if key not in self.m2:
            opts = []
            for t in live:
                if t in used:
                    continue
                v = 0.0
                for sx in range(4):
                    if t in self.br.w3[r, q, sx]:
                        v += best(self.final(r, q, sx, used | {t}))
                    else:
                        v += self.D2[r, q, sx]
                opts.append((t, v))
            self.m2[key] = (opts, self.D2[r, q].sum())
        return self.m2[key]

    def quarter(self, r, used):
        games = self.br.qf[r]
        live = [t for g in games for t in g]
        key = (r, tuple(t in used for t in live))
        if key not in self.m1:
            opts = []
            for g1, g2 in itertools.combinations(games, 2):
                for a in g1:
                    for b in g2:
                        if a in used or b in used:
                            continue
                        v = 0.0
                        for q in range(16):
                            w = self.br.w2[r, q]
                            if a in w and b in w:
                                v += best(self.semi(r, q, used | {a, b}))
                            else:
                                v += self.D1[r, q]
                        opts.append(((a, b), v))
            self.m1[key] = (opts, self.D1[r].sum())
        return self.m1[key]

    def first(self):
        opts = []
        for g1, g2 in itertools.combinations(R1_GAMES, 2):
            for a in g1:
                for b in g2:
                    v = 0.0
                    for r in range(16):
                        w = self.br.w1[r]
                        if a in w and b in w:
                            v += best(self.quarter(r, frozenset((a, b))))
                        else:
                            v += self.D0[r]
                    opts.append(((a, b), v))
        return opts, self.D0.sum()

    def slates_survived(self, pair=None):
        """Follow the best plan (first-round pair fixed if given): slates survived per outcome,
        and the picks made at each node."""
        d = np.zeros((16, 16, 4, 2), dtype=int)
        picks = {}
        if pair is None:
            pair = max(self.first()[0], key=lambda o: o[1])[0]
        picks[()] = pair
        for r in range(16):
            if not set(pair) <= set(self.br.w1[r]):
                continue
            used = frozenset(pair)
            opts, _ = self.quarter(r, used)
            qp = max(opts, key=lambda o: o[1])[0]
            picks[r,] = qp
            for q in range(16):
                if not set(qp) <= set(self.br.w2[r, q]):
                    d[r, q] = 1
                    continue
                u2 = used | set(qp)
                opts, _ = self.semi(r, q, u2)
                if not opts:
                    d[r, q] = 2
                    continue
                sp = max(opts, key=lambda o: o[1])[0]
                picks[r, q] = sp
                for sx in range(4):
                    if sp not in self.br.w3[r, q, sx]:
                        d[r, q, sx] = 2
                        continue
                    opts, _ = self.final(r, q, sx, u2 | {sp})
                    if not opts:
                        d[r, q, sx] = 3
                        continue
                    fp = max(opts, key=lambda o: o[1])[0]
                    picks[r, q, sx] = fp
                    a, b = self.br.w3[r, q, sx]
                    d[r, q, sx, 1 if fp == a else 0] = 4
                    d[r, q, sx, 0 if fp == a else 1] = 3
        return d, picks


def best(node):
    opts, dead = node
    return max(v for _, v in opts) if opts else dead


# ---------------------------------------------------------------- the field
def field_alive(br, n_field, mix, alpha=4, rounds=6):
    """The field model. Uncalibrated for CFP. mix = [(kind, share of field, sharpness)]; every
    entry picks from its own unused live teams:
      myopic  - weight = (chance its picks win this slate) ** alpha
      planner - weight = (chance it survives the whole contest with that pick) ** sharpness
      sharp   - weight = (expected prize share with that pick, against this same field) ** sharpness
                (found by repeated best reply; the sharp group is the average of the rounds)
    planner and sharp fall back to myopic when no pick has any value.

    Returns expected field entries alive after each slate per outcome, in total (lam, shape
    5,16,16,4,2) and by kind, plus pick shares and how entries end."""
    surv = Plan(br, np.stack([br.P * 0] * 4 + [br.P]))     # value = chance of surviving all four
    zero = [np.zeros((16, 16, 4, 2), dtype=int)] * 4

    def choose(opts, p_now, power):
        if not opts:
            return []
        w = [max(v, 0.0) ** power for _, v in opts] if power else [0.0]
        if sum(w) <= 0:
            w = [math.prod(p_now[t] for t in (o if isinstance(o, tuple) else (o,))) ** alpha for o, _ in opts]
        tot = sum(w)
        return [(o, x / tot) for (o, _), x in zip(opts, w)]

    def run(plan, power, share):
        """One kind of entry, as a share of the field. power=None means myopic."""
        lam = np.zeros((5, 16, 16, 4, 2))
        lam[0] = share
        o1, oq, ran_sf, ran_f = np.zeros(12), np.zeros(12), 0.0, 0.0
        start = choose(plan.first()[0], br.p_r, power)
        for (x, y), p in start:
            o1[x] += share * p
            o1[y] += share * p
        for r in range(16):
            w1 = set(br.w1[r])
            alive = {}
            for pair, p in start:
                if set(pair) <= w1:
                    alive[frozenset(pair)] = alive.get(frozenset(pair), 0) + share * p
            lam[1, r] += sum(alive.values())
            after_q = {}
            for used, mass in alive.items():
                for pair, p in choose(plan.quarter(r, used)[0], br.p_q[r], power):
                    if r == 15:
                        oq[pair[0]] += mass * p
                        oq[pair[1]] += mass * p
                    for q in range(16):
                        if set(pair) <= set(br.w2[r, q]):
                            live = {t for g in br.sf[r, q] for t in g}
                            k = (q, (used | set(pair)) & live)
                            after_q[k] = after_q.get(k, 0) + mass * p
            after_s = {}
            for (q, used), mass in after_q.items():
                lam[2, r, q] += mass
                picks = choose(plan.semi(r, q, used)[0], br.p_s[r, q], power)
                if not picks:
                    ran_sf += mass * br.P[r, q].sum()
                for t, p in picks:
                    for sx in range(4):
                        if t in br.w3[r, q, sx]:
                            k = (q, sx, (used | {t}) & set(br.w3[r, q, sx]))
                            after_s[k] = after_s.get(k, 0) + mass * p
            for (q, sx, used), mass in after_s.items():
                lam[3, r, q, sx] += mass
                x, y = br.w3[r, q, sx]
                picks = choose(plan.final(r, q, sx, used)[0], br.p_f[r, q, sx], power)
                if not picks:
                    ran_f += mass * br.P[r, q, sx].sum()
                for t, p in picks:
                    lam[4, r, q, sx, 1 if t == x else 0] += mass * p
        pairs = {pair: share * p for pair, p in start}
        return {"lam": lam * n_field, "o1": o1, "oq": oq, "ran_sf": ran_sf, "ran_f": ran_f, "pairs": pairs}

    parts = {}
    for kind, share, power in mix:
        if share > 0:                       # sharp entries start as planners
            parts[kind] = run(surv, None if kind == "myopic" else power, share)
    for kind, share, power in mix:
        if kind != "sharp" or share <= 0:
            continue
        hist = []
        for _ in range(rounds):
            lam = sum(x["lam"] for x in parts.values())
            hist.append(run(Plan(br, br.P * Payout(lam, 1).marginal(zero)), power, share))
            parts[kind] = {k: sum(h[k] for h in hist) / len(hist) for k in hist[0] if k != "pairs"}
            parts[kind]["pairs"] = {pr: sum(h["pairs"][pr] for h in hist) / len(hist) for pr in hist[0]["pairs"]}
    lam = sum(x["lam"] for x in parts.values())
    oq = sum(x["oq"] for x in parts.values())
    reach_sf = float((br.P * lam[2]).sum()) / n_field
    reach_f = float((br.P * lam[3]).sum()) / n_field
    ran_sf, ran_f = (sum(x[k] for x in parts.values()) for k in ("ran_sf", "ran_f"))
    ran = ran_sf + ran_f
    pairs = {}
    for x in parts.values():
        for pr, v in x["pairs"].items():
            pairs[pr] = pairs.get(pr, 0) + v
    return {"lam": lam, "by_kind": {k: x["lam"] for k, x in parts.items()}, "n": n_field,
            "own_r1": sum(x["o1"] for x in parts.values()), "own_qf": oq / max(oq.sum() / 2, 1e-12),
            "ran_out_all": ran, "ran_out_late": ran / reach_sf, "pairs": pairs,
            "no_pick_sf": ran_sf / reach_sf, "no_pick_final": ran_f / reach_f}


def field_equity(br, f):
    """Prize share per entry for each kind of field entry (no entries of ours in the pool).
    Winners are the survivors of the last slate anyone survived; within them each kind holds
    its share of the head count. The kinds' totals add up to the whole prize."""
    lam = f["lam"]
    out = {}
    for kind, lk in f["by_kind"].items():
        tot = (1 - np.exp(-lam[4])) * lk[4] / np.maximum(lam[4], 1e-300)
        for s in (3, 2, 1, 0):
            died, died_k = lam[s] - lam[s + 1], lk[s] - lk[s + 1]
            tot = tot + np.exp(-lam[s + 1]) * (1 - np.exp(-died)) * died_k / np.maximum(died, 1e-300)
        out[kind] = float((br.P * tot).sum()) / float(lk[0].flat[0])
    return out


# ---------------------------------------------------------------- payout
def share_of_pot(m, lam):
    """E[m / (m + K)], K ~ Poisson(lam): our m entries' share when K field entries split with us."""
    lam = np.asarray(lam, dtype=float)
    out = m / (m + lam) + m * lam / (m + lam) ** 3              # large-lam approximation
    small = lam < 200
    if small.any():
        k = np.arange(0, 500)
        x = np.maximum(lam[small], 1e-300)[:, None]
        pmf = np.exp(k * np.log(x) - x - gammaln(k + 1))
        out[small] = (pmf * (m / (m + k))).sum(1)
    return out


class Payout:
    """Our share of the prize in every outcome, given how many of our entries are alive after
    each slate. Field counts are Poisson around the field model's expected counts."""

    def __init__(self, lam, n_ours, split_clause=True):
        """split_clause=False prices the contest as if dying together paid nothing (a check on
        how much of a path's value rests on that rule)."""
        self.n = n_ours
        died = [np.maximum(lam[s - 1] - lam[s], 0) for s in range(1, 5)]   # field deaths in slate s
        none_left = [np.exp(-lam[s]) for s in range(5)]                     # no field entry survives slate s
        self.G = {(4, m): share_of_pot(m, lam[4]) for m in range(1, n_ours + 1)}
        for s in (3, 2, 1):
            for m in range(1, n_ours + 1):
                self.G[s, m] = none_left[s + 1] * share_of_pot(m, died[s])
        self.G0 = none_left[1] * share_of_pot(n_ours, died[0])
        if not split_clause:
            self.G0 = self.G0 * 0
            self.G.update({k: v * 0 for k, v in self.G.items() if k[0] < 4})
        self.alone = none_left[4]

    def share(self, A):
        """A[s-1] = our entries alive after slate s (arrays over outcomes), s = 1..4."""
        out = self.G0.copy()
        for s in (1, 2, 3, 4):                       # later slates overwrite earlier ones
            for m in range(1, self.n + 1):
                out = np.where(A[s - 1] == m, self.G[s, m], out)
        return out

    def marginal(self, others):
        """Value to the book of one more entry surviving exactly d slates, d = 0..4."""
        base = self.share(others)
        return np.stack([self.share([others[s] + (s < d) for s in range(4)]) - base for d in range(5)])


def alive_counts(ds):
    return [sum((d >= s).astype(int) for d in ds) for s in (1, 2, 3, 4)]


def solve_book(br, pay, pairs, prize, sweeps=4):
    """Our entries priced together. Each entry's first-round pair is fixed (None = free);
    every later pick is each entry's best reply to the others, repeated until stable."""
    n = len(pairs)
    ds = [np.zeros((16, 16, 4, 2), dtype=int) for _ in range(n)]
    plans, chosen = [None] * n, list(pairs)
    value = -1.0
    for _ in range(sweeps):
        for i in range(n):
            others = alive_counts([d for j, d in enumerate(ds) if j != i])
            plan = Plan(br, br.P * pay.marginal(others))
            ds[i], picks = plan.slates_survived(pairs[i])
            plans[i], chosen[i] = picks, picks[()]
        new = float((br.P * pay.share(alive_counts(ds))).sum())
        if new <= value + 1e-12:
            break
        value = new
    A = alive_counts(ds)
    return {"pairs": chosen, "ev": prize * value, "ds": ds, "plans": plans,
            "survive": float((br.P * (A[3] > 0)).sum()),
            "alone": float((br.P * (A[3] > 0) * pay.alone).sum())}


# ---------------------------------------------------------------- report
# Field scenarios: all guesses. (kind, share of field, sharpness); see field_alive.
FIELDS = {
    "naive":     [("myopic", 0.85, 0), ("planner", 0.15, 2)],
    "base":      [("myopic", 0.60, 0), ("planner", 0.40, 2)],
    "30% sharp": [("myopic", 0.30, 0), ("planner", 0.40, 3), ("sharp", 0.30, 4)],
    "60% sharp": [("myopic", 0.15, 0), ("planner", 0.25, 3), ("sharp", 0.60, 4)],
}
SEARCH = ["60% sharp", "30% sharp"]  # fields the book search is run under; 60% sharp is the calibrated one
CAP = 3704


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kalshi", nargs="?")
    ap.add_argument("--field", type=int, default=1778, help="field entries at lock, not counting ours")
    ap.add_argument("--prize", type=float, default=500040.0)
    ap.add_argument("--entries", type=int, default=4)
    a = ap.parse_args()
    path = Path(a.kalshi) if a.kalshi else sorted((HERE / "data").glob("kalshi_*.csv"))[-1]
    teams, ab = load_bracket()
    obs = load_kalshi(path, teams)
    s, h, fit = fit_strengths(obs)
    br = Bracket(s, h)
    name = lambda pair: "+".join(ab[t] for t in pair)
    zero = [np.zeros((16, 16, 4, 2), dtype=int)] * 4
    full = CAP - a.entries
    out = []
    w = out.append

    w(f"# CFP survivor plan, prices {path.stem[7:]}\n")
    w(f"Prize ${a.prize:,.0f}, winner-take-all, ${FEE:.0f} an entry. The average entry is worth "
      f"${a.prize / (a.field + a.entries):,.0f} at {a.field:,} field entries and "
      f"${a.prize / CAP:,.0f} if the contest fills ({CAP:,}). **Every EV below is a multiple of the average "
      f"entry (1.0x = average).** Multiply by those dollar figures to price it.\n")

    # 1. prices
    w("## 1. Kalshi against the one-strength fit (chance, %)\n")
    w("| team | R1 game | fit | make SF | fit | make final | fit | title | fit | biggest gap |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    pc = lambda x: "" if x is None else f"{100 * x:.0f}"
    for t in range(12):
        cells, gaps = [], []
        for m in ["game", "sf", "final", "champ"]:
            o, f = obs.get((m, t)), fit.get((m, t))
            cells += [pc(o), pc(f) if (m != "game" or t >= 4) else ""]
            if o is not None:
                gaps.append((abs(f - o), f"{m} {100 * (f - o):+.1f}"))
        w(f"| {ab[t]} | " + " | ".join(cells) + f" | {max(gaps)[1] if gaps else ''} |")
    worst = max((abs(fit[k] - obs[k]), k) for k in obs)
    w(f"\nLargest disagreement: {ab[worst[1][1]]} {worst[1][0]}, {100 * worst[0]:.1f} points. "
      f"First-round host edge in the fit: {h:+.2f} (log-odds).\n")
    w("First-round games (fit): " + "; ".join(
        f"{ab[x]} {100 * br.p_r[x]:.0f}% v {ab[y]}" for x, y in R1_GAMES) + ".\n")

    # 2. field scenarios and how they compare with past pools
    cols = [(label, a.field) for label in FIELDS] + [(label, full) for label in SEARCH]
    head = [f"{label}{' (full)' if n == full else ''}" for label, n in cols]
    fields = {(label, n): field_alive(br, n, FIELDS[label]) for label, n in cols}
    w("## 2. Field scenarios (uncalibrated for CFP)\n")
    w("Myopic entries take this slate's favourites. Planners keep a path to the end alive. Sharp entries "
      "also chase prize share against this same field. The last columns check each field against itself: "
      "the kinds' prize shares add up to the whole prize.\n")
    w("| field | " + " | ".join(ab[4:]) + " | top pair | no pick at SF | no pick at final | "
      "no one survives final | final survivors per 1,000 | value of a field entry by kind (x average) | sum |")
    w("|---|" + "---|" * 15)
    for label in FIELDS:
        f = fields[label, a.field]
        eq = field_equity(br, f)
        tot = sum(eq[k] * float(f["by_kind"][k][0].flat[0]) for k in eq)
        w(f"| {label} | " + " | ".join(f"{100 * x:.0f}%" for x in f["own_r1"][4:])
          + f" | {100 * max(f['pairs'].values()):.0f}% | {100 * f['no_pick_sf']:.0f}% | "
          f"{100 * f['no_pick_final']:.0f}% | "
          f"{100 * float((br.P * np.exp(-f['lam'][4])).sum()):.0f}% | "
          f"{1000 * float((br.P * f['lam'][4]).sum()) / f['n']:.1f} | "
          + ", ".join(f"{k} {v * f['n']:.2f}" for k, v in eq.items()) + f" | {100 * tot:.1f}% |")
    w("\n'No pick' = share of entries still alive going into that slate that have no unused live team.\n")
    w("**Calibration (pulled 12-17, data/past/).** The two January 2026 NFL playoff pools on Splash have this "
      "contest's exact shape (pick 2, pick 2, pick 1, pick 1; 2,223 entries each). In them: the most-picked "
      "first-round team had 29-30%, the most-picked pair 7%, 7% had no pick at the semifinal slate, 65-67% had "
      "no pick at the final, and 11 and 16 entries survived the final (5-7 per 1,000). No all-die split "
      "happened. The **60% sharp** field is the closest match on the no-pick rates; real fields spread their "
      "first-round picks even wider than it does. Those pools are one set of results in another sport, so "
      "this is a pointer, not a fit.\n")

    # 3. single entry
    rank = {}
    for key, f in fields.items():
        opts, _ = Plan(br, br.P * Payout(f["lam"], 1).marginal(zero)).first()
        rank[key] = {pair: v * (f["n"] + 1) for pair, v in opts}
    noclause = {pair: v * (a.field + 1) for pair, v in Plan(
        br, br.P * Payout(fields["base", a.field]["lam"], 1, False).marginal(zero)).first()[0]}
    base = rank["base", a.field]
    order = sorted(base, key=lambda p: -np.mean([rank[k][p] / max(rank[k].values()) for k in cols]))
    rel = {p: [1 - rank[k][p] / max(rank[k].values()) for k in cols] for p in base}
    surv = dict(Plan(br, np.stack([br.P * 0] * 4 + [br.P])).first()[0])
    w("## 3. One entry: every first-round pair, best continuation behind it (x average entry)\n")
    w("Sorted by the average rank across the field scenarios. TIE / CLOSE: the gap to the first row, averaged "
      "over the scenarios, is within 1 / 2 standard deviations of that gap across scenarios. The numbers are "
      "computed exactly, so the field guess is the only noise.\n")
    w("| pair | both win R1 | " + " | ".join(head) + " | base without the all-die split | max survival | label |")
    w("|---|---|" + "---|" * len(cols) + "---|---|---|")
    for i, p in enumerate(order):
        g = float(np.mean(rel[p]) - np.mean(rel[order[0]]))
        sd = float(np.std(np.array(rel[p]) - np.array(rel[order[0]])))
        lab = "TOP" if i == 0 else "TIE" if g <= sd else "CLOSE" if g <= 2 * sd else ""
        w(f"| {name(p)} | {100 * br.p_r[p[0]] * br.p_r[p[1]]:.0f}% | "
          + " | ".join(f"{rank[k][p]:.1f}" for k in cols)
          + f" | {noclause[p]:.1f} | {100 * surv[p]:.1f}% | {lab} |")
    w("\nFirst choice by field: " + "; ".join(
        f"{hd} {name(max(rank[k], key=rank[k].get))}" for hd, k in zip(head, cols)) + ".\n")

    # 4. our entries together
    n_e, half = a.entries, a.entries // 2
    cands = order[:10]
    pays = {k: Payout(f["lam"], n_e) for k, f in fields.items()}
    mult = lambda b, k: b["ev"] / a.prize * (fields[k]["n"] + n_e) / n_e

    def clones(pay):
        """All entries identical on every pick, never splitting."""
        MP = br.P * np.stack([pay.share([n_e * (s < d) * np.ones((16, 16, 4, 2), dtype=int) for s in range(4)])
                              for d in range(5)])
        plan = Plan(br, MP)
        pair = max(plan.first()[0], key=lambda o: o[1])[0]
        d, picks = plan.slates_survived(pair)
        A = alive_counts([d] * n_e)
        return {"pairs": [pair] * n_e, "ev": a.prize * float((br.P * pay.share(A)).sum()), "ds": [d] * n_e,
                "plans": [picks] * n_e, "survive": float((br.P * (A[3] > 0)).sum()),
                "alone": float((br.P * (A[3] > 0) * pay.alone).sum())}

    w(f"## 4. Our {n_e} entries priced together (x average entry, per entry)\n")
    w("First-round pairs are fixed by the structure; later picks are each entry's best reply to the others, "
      "so entries that start identical split later only where splitting pays. 'Clones' never split. Searched "
      "over the top 10 pairs of section 3, once under each of two fields; the best two of each structure are "
      "shown, then priced under every field.\n")
    w("| searched under | structure | first-round pairs | " + " | ".join(head)
      + " | any of ours survives the final | wins it alone |")
    w("|---|---|---|" + "---|" * len(cols) + "---|---|")
    best_books = {}
    for label in SEARCH:
        key = (label, a.field)
        top = lambda sets: sorted((solve_book(br, pays[key], list(ps), a.prize) for ps in sets),
                                  key=lambda b: -b["ev"])[:2]
        ranked = {
            "clones (never split)": [clones(pays[key])],
            "all identical": top([p] * n_e for p in cands),
            "2 sets of twins": top([p] * half + [q] * (n_e - half) for p, q in itertools.combinations(cands, 2)),
            "all distinct": top(itertools.combinations(cands, n_e)),
        }
        for struct, bs in ranked.items():
            best_books[label, struct] = bs[0]
            for b in bs:
                evs = [mult(b, k) if k == key else
                       mult(solve_book(br, pays[k], b["pairs"], a.prize), k) for k in cols]
                if struct.startswith("clones"):
                    evs = [mult(b, k) if k == key else float("nan") for k in cols]
                w(f"| {label} | {struct} | {', '.join(name(p) for p in b['pairs'])} | "
                  + " | ".join("" if x != x else f"{x:.1f}" for x in evs)
                  + f" | {100 * b['survive']:.1f}% | {100 * b['alone']:.2f}% |")
    w("\n'Any of ours survives the final' and 'wins it alone' are under the field the book was searched in.\n")

    # the plan behind each structure, down the likeliest branch where the entry is still alive
    for (label, struct), b in best_books.items():
        if struct.startswith("clones"):
            continue
        w(f"### Plan: {struct}, searched under the {label} field\n")
        for i, (picks, d) in enumerate(zip(b["plans"], b["ds"])):
            r = max((r for r in range(16) if (r,) in picks), key=lambda r: br.P[r].sum())
            line = f"- Entry {i + 1}: R1 {name(picks[()])}. If R1 winners are {name(br.w1[r])}: QF {name(picks[r,])}."
            qs = [q for q in range(16) if (r, q) in picks]
            if qs:
                q = max(qs, key=lambda q: br.P[r, q].sum())
                line += f" If QF winners are {name(br.w2[r, q])}: SF {ab[picks[r, q]]}."
                ss = [x for x in range(4) if (r, q, x) in picks]
                if ss:
                    x = max(ss, key=lambda x: br.P[r, q, x].sum())
                    line += f" If the final is {name(br.w3[r, q, x])}: {ab[picks[r, q, x]]}."
                else:
                    line += " No unused finalist on any branch from there (alive for the all-die split only)."
            w(line + f" Survives all four slates {100 * float((br.P * (d == 4)).sum()):.2f}%.")
        w("")

    report = "\n".join(out)
    dest = HERE / "reports" / f"{path.stem[7:]}_plan.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(report + "\n")
    print(report)
    print(f"\n-> {dest}")


if __name__ == "__main__":
    main()
