# Bracket survivor

Tools for bracket-style survivor contests (one or more picks a round, a team can't be
reused, losers are out) on Splash and similar sites. First use: Kelly's $500K CFP Survivor
on Splash (first lock Fri 2026-12-18, 5:00 PM, Jon's local time).

Shared defaults: `JonBoyBeats/ops` CONVENTIONS.md. This project's own rules below win
inside this repo, and Jon's word in chat beats both.

## What's here
- `cfp/`: the college football playoff tool (track A).
  - `bracket.csv`: the 12 teams, seeds and first kickoff.
  - `pull_kalshi.py`: banks Kalshi game and round-advance prices to `data/`.
  - `survivor.py`: fits one strength per team to every price, enumerates all 2,048
    bracket outcomes, models the field, and prices first-round pairs for one entry and
    for our entries together. Writes `reports/<time>_plan.md`.
- The brief: `JonBoyBeats/ops` `briefs/2026-12-17_bracket_survivor.md`.

## How it runs
- By hand, in this chat: `python cfp/pull_kalshi.py` then
  `python cfp/survivor.py --field <entries at lock>` (about a minute). Needs `numpy` and `scipy`.
- Nothing is scheduled. Output is the report file and the chat.

## Connected to
- Reads (never writes): `JonBoyBeats/ops` (brief), `JonBoyBeats/battle-royale-research`
  (the bracket file came from `cfb/inputs/2026-12-08_cfp_bracket.csv`), and
  `JonBoyBeats/survivor-repo` (ideas only; never copy its contract here).
- Kalshi public price API. No login.

## Rules for this project
- (none yet; add a rule when Jon asks for one)

## Status
The hub chat tracks this project in `JonBoyBeats/ops` (`status/<project>.md`). When
something big lands or gets blocked, a one-line note to the hub chat is welcome. It's
not required.
