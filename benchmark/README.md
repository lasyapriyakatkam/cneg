# Benchmark corpora

**Use `cneg_pairs_test_v3.csv` and `cneg_pairs_openad_v3.csv`.** These are the
versions the reported results use. The earlier files are kept for provenance.

| file | what it is |
| --- | --- |
| **cneg_pairs_test_v3.csv** | **main corpus** — 2,268 pairs, 22 object/affordance combinations, question-conditioned (LASO/GEAL) |
| **cneg_pairs_openad_v3.csv** | **main corpus for OpenAD** — 2,548 pairs, label-conditioned |
| cneg_pairs_test.csv | v1 — 7 combinations, hazard affordances only |
| ~~cneg_pairs_test_v2.csv~~ | **retired** — subsumed by the corrected v1, see below |
| cneg_pairs_typeBD.csv | the no-hint conditions (B and D) for v1, emitted together |
| ~~cneg_pairs_typeB.csv / typeD.csv~~ | **superseded** by cneg_pairs_typeBD.csv |
| cneg_pairs_targetneg.csv | target-negation corpus (RAGNet); F is the target, so delta_F flips sign |
| cneg_pairs_instructpart.csv | 2D corpus for the RAGNet arm |
| *_REVIEW.csv | intermediate hand-check outputs, not used for results |

## Version history

**v1 -> v2.** Control words `screen` (mug) and `keyboard` (bottle) turned out to
occur in the training questions — 4 and 17 times — so they were not "absent"
parts. Replaced with `hinge` and `wheel`, both verified to occur zero times.

**v2 retired.** v2 existed only to carry the control-word fix to v1. Once `tip`
was also corrected in v1 (see below), the two corpora became byte-identical, so
v2 is a duplicate with no distinguishing content and has been dropped.
`pointrefer_v2` and `geal_v2` are no longer produced; use the v1 result sets,
which now carry the same audited vocabulary. Nothing is lost — every word that
made v2 different from v1 is present in the corrected v1.

**v2 -> v3.** Two changes. `tip` was replaced with `blade` for the `stab`
condition: LASO's own stab questions say "blade" for both knife and scissors,
and `tip` occurs in 49 questions across five affordances while `blade` occurs in
8 within one. And the corpus was extended past hazard affordances to include
`contain`, `pour`, `listen` and `wear`, which is where the largest effect turned
out to be.

**Corpus construction fixes (applied to every corpus).**

- `negate()` preserved the wrong register. It stripped a trailing `?` but not a
  trailing `.`, so 342 of 2,268 v3 rows read *"Describe your grasp method on the
  knife., but not the blade?"* — a stray period mid-sentence and a declarative
  forced into a question, in the negated half only. The exclusion clause is now
  identical in both registers; only sentence-final punctuation follows the
  original.
- `tip` and `screen` survived in the no-hint conditions. The v1 -> v2 -> v3
  corrections were applied to the A/C corpus but never reached type B/D, which
  had no generator at all. B and D are now emitted together by
  `typeB_review.py expand`, so their symmetry is structural.
- `names_target_part` is now a column. `A_redundant` assumed the affirmative
  names the target part; only 33% of rows do, ranging 67% (knife, scissors) to
  0% (bag, bowl, earphone, faucet, hat). Split on the column, not the label.

**Known limitation.** No minimum forbidden-region size: 14% of v3 rows have
regions under 20 points, some as small as 3. Shown not to drive the results —
restricting to >=20 or >=30 points moves the `contain` effect by less than 0.02.
