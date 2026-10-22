#!/usr/bin/env python3
"""Citation-chase: has anyone separated negation attraction from dilution, or tested word familiarity?

    python3 s2_label_audit_check.py            # login node, any env (stdlib only)
    python3 s2_label_audit_check.py --show-all # also print every non-flagged title

Pulls every paper citing each seed from the Semantic Scholar Graph API and flags
those whose title/abstract mention BOTH annotation/label quality AND safety/hazard.
Seeds given by arXiv id, or by title (resolved through the search endpoint).
"""
import argparse, csv, json, os, random, re, sys, time, urllib.error, urllib.parse, urllib.request

SEEDS = [  # (label, arXiv id, title fallback)
    ("NegBench (affirmation bias)", "ARXIV:2501.09425", "Vision-Language Models Do Not Understand Negation"),
    ("NegGrasp", "ARXIV:2609.00555", "Potential-Guided Particle Steering for Negation-Constrained Dexterous Grasping"),
    ("How LMs Process Negation", "ARXIV:2605.03052", "How Language Models Process Negation"),
]
BASE = "https://api.semanticscholar.org/graph/v1"
FIELDS = "title,year,venue,abstract,externalIds"
LABEL = r"\b(3d|point cloud|robot\w*|grasp\w*|affordance|spatial|segment\w*|grounding|manipulat\w*)\b"
SAFETY = r"\b(attraction|dilut\w*|famil\w*|frequen\w*|lexic\w*|shortcut|noun|mechanis\w*|attention|vocabular\w*|unseen word)\b"

KEY = os.environ.get("S2_API_KEY")  # optional free key from semanticscholar.org/product/api

def fetch(url, tries=8):
    req = urllib.request.Request(url, headers={"x-api-key": KEY} if KEY else {})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 and k < tries - 1:
                ra = e.headers.get("Retry-After") if e.headers else None
                wait = float(ra) if ra and ra.isdigit() else min(120, 2 ** (k + 2)) + random.uniform(0, 3)
                print(f"   rate-limited, waiting {wait:.0f}s (attempt {k + 1}/{tries})", file=sys.stderr)
                time.sleep(wait); continue
            if e.code == 404:
                return None
            raise
        except urllib.error.URLError:
            if k < tries - 1:
                time.sleep(5 * (k + 1)); continue
            raise

def resolve(pid, title, fetcher=fetch):
    if pid:
        p = fetcher(f"{BASE}/paper/{pid}?fields=title")
        if p: return pid
    q = urllib.parse.quote(title)
    r = fetcher(f"{BASE}/paper/search?query={q}&limit=1&fields=title")
    if r and r.get("data"):
        return r["data"][0]["paperId"]
    return None

def citations(pid, fetcher=fetch):
    out, off = [], 0
    while True:
        page = fetcher(f"{BASE}/paper/{pid}/citations?fields={FIELDS}&limit=1000&offset={off}")
        if not page: break
        out += [d["citingPaper"] for d in page.get("data", []) if d.get("citingPaper")]
        if "next" not in page: break
        off = page["next"]; time.sleep(1)
    return out

def flags(p):
    t = f"{p.get('title') or ''} {p.get('abstract') or ''}".lower()
    return bool(re.search(LABEL, t)), bool(re.search(SAFETY, t)), p.get("abstract") is None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--show-all", action="store_true")
    a = ap.parse_args(); rows = []
    for name, pid, title in SEEDS:
        time.sleep(3)  # space out seeds to stay under the shared quota
        rid = resolve(pid, title)
        print(f"\n=== papers citing {name} ({rid}) ===")
        if not rid:
            print("   could not resolve on Semantic Scholar"); continue
        cs = citations(rid); print(f"   {len(cs)} citing papers retrieved")
        hits = []; noabs = 0
        for p in cs:
            l, s, m = flags(p); noabs += m
            ax = (p.get("externalIds") or {}).get("ArXiv", "")
            rows.append(dict(seed=name, title=p.get("title"), year=p.get("year"), arxiv=ax,
                             label_words=l, safety_words=s, abstract_missing=m))
            if l and s: hits.append((p.get("year") or 0, p.get("title"), ax))
        print(f"   {noabs} have no abstract (title-only match)")
        print(f"   {len(hits)} mention BOTH a spatial/robot setting AND a mechanism/familiarity term (newest first):")
        for y, t, ax in sorted(hits, reverse=True):
            print(f"     {y}  {t}  {('arXiv:' + ax) if ax else ''}")
        if a.show_all:
            for p in cs:
                l, s, _ = flags(p)
                if not (l and s): print(f"       {p.get('year')}  {p.get('title')}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2_negation_check.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {out}")

if __name__ == "__main__":
    main()
