#!/usr/bin/env python3
"""Citation-chase on Semantic Scholar: does anyone already calibrate keep-out regions for grasping?

    python3 s2_citation_check.py                  # login node (needs internet), any env
    python3 s2_citation_check.py --show-all       # also list every non-matching citation title

Pulls EVERY paper citing each seed from the Semantic Scholar Graph API, then flags
the ones whose title/abstract touch robots or grasping AND regions or hazards.

Seeds:
  arXiv:2208.02814  Conformal Risk Control (Angelopoulos et al., ICLR 2024)
  arXiv:2609.00555  NegGrasp (Kim, Kim & Lee, Sep 2026) -- a month old, so expect few

Standard library only. Unauthenticated requests share a public rate limit, so the
script retries on HTTP 429 with backoff. Writes s2_citations.csv beside itself.
"""
import argparse, csv, json, os, re, sys, time, urllib.error, urllib.request

SEEDS = {
    "arXiv:2208.02814": "Conformal Risk Control",
    "arXiv:2609.00555": "NegGrasp",
}
API = "https://api.semanticscholar.org/graph/v1/paper/{pid}/citations"
FIELDS = "title,year,venue,abstract,externalIds"

# a citing paper is relevant if it hits BOTH groups
ROBOT = r"robot|grasp|manipulat|gripper|end[- ]effector|pick|affordance"
REGION = (r"keep[- ]out|forbidden|no[- ]touch|avoid|hazard|unsafe|safety|"
          r"segment|part|region|mask|contact|point cloud|3d")
NEGATION = r"negat|do not|don't|avoid"


def fetch(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and k < tries - 1:
                wait = 5 * (k + 1)
                print(f"   rate-limited, waiting {wait}s", file=sys.stderr); time.sleep(wait); continue
            if e.code == 404:
                return None
            raise
        except urllib.error.URLError:
            if k < tries - 1:
                time.sleep(5 * (k + 1)); continue
            raise
    return None


def all_citations(pid, fetcher=fetch):
    out, offset = [], 0
    while True:
        url = f"{API.format(pid=pid)}?fields={FIELDS}&limit=1000&offset={offset}"
        page = fetcher(url)
        if page is None:
            print(f"   {pid}: not found on Semantic Scholar (yet)", file=sys.stderr); break
        out += [d["citingPaper"] for d in page.get("data", []) if d.get("citingPaper")]
        if "next" not in page:
            break
        offset = page["next"]
        time.sleep(1)
    return out


def score(p):
    text = f"{p.get('title') or ''} {p.get('abstract') or ''}".lower()
    r, g, n = (bool(re.search(x, text)) for x in (ROBOT, REGION, NEGATION))
    return r, g, n, (p.get("abstract") is None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-all", action="store_true")
    args = ap.parse_args()
    rows = []
    for pid, name in SEEDS.items():
        print(f"\n=== papers citing {name} ({pid}) ===")
        cites = all_citations(pid)
        print(f"   {len(cites)} citing papers retrieved")
        hits, no_abs = [], 0
        for p in cites:
            r, g, n, missing = score(p)
            no_abs += missing
            arxiv = (p.get("externalIds") or {}).get("ArXiv", "")
            rows.append(dict(seed=name, title=p.get("title"), year=p.get("year"),
                             venue=p.get("venue"), arxiv=arxiv, robot=r, region=g,
                             negation=n, abstract_missing=missing))
            if r and g:
                hits.append((n, p.get("year") or 0, p.get("title"), arxiv))
        print(f"   {no_abs} have no abstract on record -- matched on title only")
        print(f"   {len(hits)} touch robots/grasping AND regions/hazards (newest first):")
        for n, y, t, a in sorted(hits, key=lambda h: (-h[0], -h[1])):
            print(f"     {'[NEG] ' if n else '      '}{y}  {t}  {('arXiv:' + a) if a else ''}")
        if args.show_all:
            print("   --- all other citing titles ---")
            for p in cites:
                r, g, *_ = score(p)
                if not (r and g):
                    print(f"       {p.get('year')}  {p.get('title')}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2_citations.csv")
    if rows:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {out}")
    print("\nRead every flagged title. [NEG] marks ones that also mention negation or avoidance --")
    print("those are the likeliest overlaps. A flag is a reason to open the paper, not a verdict.")


if __name__ == "__main__":
    main()
