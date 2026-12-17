"""Which drift signal tells a topic switch from a follow-up? (for the semantic predictor)

  python main.py drift bench/results/convo-<time>/turns.csv

Reads the semantic predictor's per-turn signals from a `main.py convo` run (columns sig_*,
logged by SemanticPredictor._signals) and the conversations' per-turn `switch` labels, and
reports for every signal how well it separates switch turns from same-topic turns:

    AUC = P(signal on a random switch turn > signal on a random same-topic turn)
          (ties count 1/2; 0.5 = no better than chance, 1.0 = perfect)

separately on the "tune" and "holdout" conversations, so a signal picked on one half can be
checked on the other. Derived signals (noise-corrected routing drift, hidden-state drift minus
its floor) are computed here, so new formulas need no new benchmark run.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# Function: auc
# Params:
#     pos (list[float]): signal values on switch turns.
#     neg (list[float]): signal values on same-topic turns.
# Returns:
#     float | None: the Mann-Whitney AUC (module docstring); None if either list is empty.
# Usage:
#     auc([0.9, 0.8], [0.1, 0.85])  -> 0.75
def auc(pos, neg):
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


# Function: derive
# Params:
#     r (dict): one turns.csv row (strings).
# Returns:
#     dict[str, float | None]: every signal of the row: the logged sig_* columns plus
#         route_minus_floor   raw - (floor + floor_prev) / 2
#         route_over_floor    raw / ((floor + floor_prev) / 2)
#         sess_minus_floor    session drift - floor
#         hid_<l>_minus_floor hidden-state drift - its even/odd floor
# Description:
#     The floors estimate how different two samples of the same topic look (few tokens over
#     many experts), so subtracting or dividing by them is the noise correction to compare.
# Usage:
#     sig = derive(row)
def derive(r):
    out = {k[4:]: _f(v) for k, v in r.items() if k.startswith("sig_")}
    raw, fl, fp = out.get("route_raw"), out.get("floor"), out.get("floor_prev")
    floors = [x for x in (fl, fp) if x is not None]
    if raw is not None and floors:
        f = sum(floors) / len(floors)
        out["route_minus_floor"] = raw - f
        out["route_over_floor"] = raw / f if f else None
    if out.get("route_sess") is not None and fl is not None:
        out["sess_minus_floor"] = out["route_sess"] - fl
    for k in [k for k in out if k.startswith("hid_") and "floor" not in k]:
        fl_h = out.get(k.replace("hid_", "hid_floor_"))
        if out[k] is not None and fl_h is not None:
            out[k + "_minus_floor"] = out[k] - fl_h
    return out


# Function: analyse
# Params:
#     rows (list[dict]): turns.csv rows of one semantic predictor.
# Returns:
#     list[dict]: per signal: auc_tune, auc_holdout, auc_all, n, and its mean on switch and
#         same-topic turns (all sets), sorted by auc_tune (best first).
# Usage:
#     table = analyse(rows)
def analyse(rows):
    labelled = [(r, derive(r)) for r in rows if r.get("switch") in ("True", "False")]
    names = sorted({k for _, s in labelled for k in s})
    out = []
    for name in names:
        def split(sel):
            pos = [s[name] for r, s in labelled if sel(r) and r["switch"] == "True" and s.get(name) is not None]
            neg = [s[name] for r, s in labelled if sel(r) and r["switch"] == "False" and s.get(name) is not None]
            return pos, neg
        pt, nt = split(lambda r: r.get("set") == "tune")
        ph, nh = split(lambda r: r.get("set") == "holdout")
        pa, na = split(lambda r: True)
        out.append({"signal": name, "auc_tune": auc(pt, nt), "auc_holdout": auc(ph, nh), "auc_all": auc(pa, na),
                    "n": len(pa) + len(na), "mean_switch": sum(pa) / len(pa) if pa else None,
                    "mean_same": sum(na) / len(na) if na else None})
    return sorted(out, key=lambda d: -(d["auc_tune"] or 0))


def format_table(table):
    f = lambda v: "   -  " if v is None else f"{v:6.3f}"
    lines = [f"{'signal':28} {'AUC tune':>8} {'holdout':>8} {'all':>8} {'n':>4} {'mean switch':>12} {'mean same':>10}"]
    for d in table:
        lines.append(f"{d['signal']:28} {f(d['auc_tune']):>8} {f(d['auc_holdout']):>8} {f(d['auc_all']):>8} "
                     f"{d['n']:4d} {f(d['mean_switch']):>12} {f(d['mean_same']):>10}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("turns", help="turns.csv of a main.py convo run")
    p.add_argument("--predictor", default="semantic", help="which predictor's rows (default: semantic)")
    args = p.parse_args(argv)
    with open(Path(args.turns), encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["predictor"] == args.predictor]
    if not rows:
        raise SystemExit(f"no rows for predictor {args.predictor!r} in {args.turns}")
    table = analyse(rows)
    print(format_table(table))
    return table


if __name__ == "__main__":
    main()
