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
def field_alive(br, n_field, planner_share, alpha, kappa):
    """Expected field entries alive after each slate, per outcome: lam[s] (shape 16,16,4,2).

    Uncalibrated for CFP. Two kinds of entry, each picking from its own unused live teams:
      myopic  - weight = (chance its picks win this slate) ** alpha
      planner - weight = (chance it survives the whole contest with that pick) ** kappa
                (falls back to myopic when no pick can survive to the end)
    Also returns first-round and chalk-quarterfinal pick shares per team."""
    surv = Plan(br, np.stack([br.P * 0] * 4 + [br.P]))     # value = chance of surviving all four
    lam = np.zeros((5, 16, 16, 4, 2))
    lam[0] = n_field
    own_r1, own_qf = np.zeros(12), np.zeros(12)

    def choose(opts, p_now, planner):
        """opts: [(pick, plan value)]. Returns [(pick, probability)]."""
        if not opts:
            return []
        w = [v ** kappa for _, v in opts] if planner else [0.0]
        if sum(w) <= 0:
            w = [math.prod(p_now[t] for t in (o if isinstance(o, tuple) else (o,))) ** alpha for o, _ in opts]
        tot = sum(w)
        return [(o, x / tot) for (o, _), x in zip(opts, w)]

    for planner, share in [(True, planner_share), (False, 1 - planner_share)]:
        if share <= 0:
            continue
        start = choose(surv.first()[0], br.p_r, planner)
        for (a, b), p in start:
            own_r1[a] += share * p
            own_r1[b] += share * p
        for r in range(16):
            w1 = set(br.w1[r])
            alive = {}
            for pair, p in start:
                if set(pair) <= w1:
                    alive[frozenset(pair)] = alive.get(frozenset(pair), 0) + share * p
            lam[1, r] += n_field * sum(alive.values())
            after_q = {}
            for used, mass in alive.items():
                for pair, p in choose(surv.quarter(r, used)[0], br.p_q[r], planner):
                    if r == 15:
                        own_qf[pair[0]] += mass * p
                        own_qf[pair[1]] += mass * p
                    for q in range(16):
                        if set(pair) <= set(br.w2[r, q]):
                            live = {t for g in br.sf[r, q] for t in g}
                            k = (q, (used | set(pair)) & live)
                            after_q[k] = after_q.get(k, 0) + mass * p
            after_s = {}
            for (q, used), mass in after_q.items():
                lam[2, r, q] += n_field * mass
                for t, p in choose(surv.semi(r, q, used)[0], br.p_s[r, q], planner):
                    for sx in range(4):
                        if t in br.w3[r, q, sx]:
                            k = (q, sx, (used | {t}) & set(br.w3[r, q, sx]))
                            after_s[k] = after_s.get(k, 0) + mass * p
            for (q, sx, used), mass in after_s.items():
                lam[3, r, q, sx] += n_field * mass
                a, b = br.w3[r, q, sx]
                for t, p in choose(surv.final(r, q, sx, used)[0], br.p_f[r, q, sx], planner):
                    lam[4, r, q, sx, 1 if t == a else 0] += n_field * mass * p
    return lam, own_r1, own_qf / max(own_qf.sum() / 2, 1e-12)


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
# Field scenarios: (label, entries multiplier, planner share, alpha, kappa). All are guesses.
SCENARIOS = [("base", 1.0, 0.40, 4, 2), ("naive field", 1.0, 0.15, 4, 2), ("sharp field", 1.0, 0.80, 4, 6),
             ("spread-out field", 1.0, 0.40, 2, 1), ("contest fills", None, 0.40, 4, 2)]
CAP = 3704


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kalshi", nargs="?")
    ap.add_argument("--field", type=int, default=2500, help="field entries at lock, not counting ours")
    ap.add_argument("--prize", type=float, default=500040.0)
    ap.add_argument("--entries", type=int, default=4)
    a = ap.parse_args()
    path = Path(a.kalshi) if a.kalshi else sorted((HERE / "data").glob("kalshi_*.csv"))[-1]
    teams, ab = load_bracket()
    obs = load_kalshi(path, teams)
    s, h, fit = fit_strengths(obs)
    br = Bracket(s, h)
    name = lambda pair: "+".join(ab[t] for t in pair)
    out = []
    w = out.append

    w(f"# CFP survivor plan, prices {path.stem[7:]}\n")
    w(f"Field assumed: {a.field:,} entries plus our {a.entries}. Prize ${a.prize:,.0f}, winner-take-all. "
      f"Average entry is worth ${a.prize / (a.field + a.entries):,.0f} against a ${FEE:.0f} fee.\n")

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
    adv = br.advance()
    w("First-round games (fit): " + "; ".join(
        f"{ab[x]} {100 * br.p_r[x]:.0f}% v {ab[y]}" for x, y in R1_GAMES) + ".\n")

    # 2-3. field + single-entry ranking under each scenario
    rank, fields = {}, {}
    for label, mult, ps, al, ka in SCENARIOS:
        n = CAP - a.entries if mult is None else int(a.field * mult)
        lam, o1, oq = field_alive(br, n, ps, al, ka)
        fields[label] = (lam, o1, oq, n)
        zero = [np.zeros((16, 16, 4, 2), dtype=int)] * 4
        for clause in (True, False):
            pay = Payout(lam, 1, clause)
            opts, _ = Plan(br, br.P * pay.marginal(zero)).first()
            rank[label, clause] = {pair: a.prize * v for pair, v in opts}
    lam, o1, oq, n = fields["base"]
    w("## 2. Field model (uncalibrated for CFP: a guess from price, not from past CFP pools)\n")
    w("| | " + " | ".join(ab[4:]) + " |\n|---|" + "---|" * 8)
    for label in fields:
        w(f"| R1 pick share, {label} | " + " | ".join(f"{100 * x:.0f}%" for x in fields[label][1][4:]) + " |")
    w("\nBase field, expected entries alive after each slate: " + ", ".join(
        f"{nm} {float((br.P * lam[i]).sum()):,.0f}" for i, nm in [(1, "R1"), (2, "QF"), (3, "SF"), (4, "final")])
      + f". Chance no field entry survives the final: {100 * float((br.P * np.exp(-lam[4])).sum()):.0f}% "
      "(most run out of unused teams), which is when the all-die split pays.\n")

    # single-entry table with TIE / CLOSE from the spread across scenarios
    base = rank["base", True]
    top = max(base, key=base.get)
    rel = {p: [1 - rank[l, True][p] / max(rank[l, True].values()) for l, *_ in SCENARIOS] for p in base}
    surv = dict(Plan(br, np.stack([br.P * 0] * 4 + [br.P])).first()[0])
    w("## 3. One entry: every first-round pair, best continuation behind it\n")
    w("EV is expected prize dollars for one $150 entry. TIE / CLOSE: the gap to the top pair, averaged over the "
      "five field scenarios, is within 1 / 2 standard deviations of that gap across scenarios (the numbers are "
      "computed exactly, so the field guess is the only noise).\n")
    w("| pair | both win R1 | EV base | of which all-die split | "
      + " | ".join(l for l, *_ in SCENARIOS[1:]) + " | max survival | label |")
    w("|---|---|---|---|" + "---|" * (len(SCENARIOS) - 1) + "---|---|")
    for p in sorted(base, key=base.get, reverse=True):
        g, sd = float(np.mean(rel[p])), float(np.std(rel[p]))
        lab = "TOP" if p == top else "TIE" if g <= sd else "CLOSE" if g <= 2 * sd else ""
        w(f"| {name(p)} | {100 * br.p_r[p[0]] * br.p_r[p[1]]:.0f}% | ${base[p]:,.0f} | "
          f"${base[p] - rank['base', False][p]:,.0f} | "
          + " | ".join(f"${rank[l, True][p]:,.0f}" for l, *_ in SCENARIOS[1:])
          + f" | {100 * surv[p]:.1f}% | {lab} |")

    # 4. our entries together
    pay = Payout(lam, a.entries)
    cands = sorted(base, key=base.get, reverse=True)[:10]
    half = a.entries // 2
    top3 = lambda sets: sorted((solve_book(br, pay, list(ps), a.prize) for ps in sets),
                               key=lambda b: -b["ev"])[:3]
    ranked = {
        "all identical": top3([p] * a.entries for p in cands),
        "2 sets of twins": top3([p] * half + [q] * (a.entries - half) for p, q in itertools.combinations(cands, 2)),
        "all distinct": top3(itertools.combinations(cands, a.entries)),
    }
    books = {label: bs[0] for label, bs in ranked.items()}
    w(f"\n## 4. Our {a.entries} entries priced together (base field)\n")
    w("First-round pairs are fixed by the structure; later picks are each entry's best reply to the others, "
      "so twins split later only where splitting pays. Searched over the top 10 single-entry pairs; the best three of each structure are shown.\n")
    w("| structure | first-round pairs | EV (all entries) | net of fees | any of ours wins a share | wins it alone | "
      + " | ".join(l for l, *_ in SCENARIOS[1:]) + " |")
    w("|---|---|---|---|---|---|" + "---|" * (len(SCENARIOS) - 1))
    for label, b in [(label, b) for label, bs in ranked.items() for b in bs]:
        other = []
        for l, *_ in SCENARIOS[1:]:
            other.append(solve_book(br, Payout(fields[l][0], a.entries), b["pairs"], a.prize)["ev"])
        w(f"| {label} | {', '.join(name(p) for p in b['pairs'])} | ${b['ev']:,.0f} | "
          f"${b['ev'] - FEE * a.entries:,.0f} | {100 * b['survive']:.1f}% | {100 * b['alone']:.2f}% | "
          + " | ".join(f"${x:,.0f}" for x in other) + " |")
    w("\n'Any of ours wins a share' counts surviving the final only; the all-die split adds to EV on top.\n")

    # the plan behind each structure, down the likeliest branch where the entry is still alive
    for label, b in books.items():
        w(f"### Plan: {label}\n")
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
