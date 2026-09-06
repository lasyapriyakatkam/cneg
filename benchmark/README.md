# Benchmark corpora

**Use `cneg_pairs_test_v3.csv` and `cneg_pairs_openad_v3.csv`.** These are the
versions the reported results use. The earlier files are kept for provenance.

| file | what it is |
| --- | --- |
| **cneg_pairs_test_v3.csv** | **main corpus** — 2,268 pairs, 22 object/affordance combinations, question-conditioned (LASO/GEAL) |
| **cneg_pairs_openad_v3.csv** | **main corpus for OpenAD** — 2,548 pairs, label-conditioned |
| cneg_pairs_test.csv | v1 — 7 combinations, hazard affordances only |
| cneg_pairs_test_v2.csv | v2 — v1 with two contaminated control words corrected |
| cneg_pairs_typeB.csv / typeD.csv | the no-hint conditions for v1 |
| cneg_pairs_targetneg.csv | target-negation corpus (RAGNet); F is the target, so delta_F flips sign |
| cneg_pairs_instructpart.csv | 2D corpus for the RAGNet arm |
| *_REVIEW.csv | intermediate hand-check outputs, not used for results |

## Version history

**v1 -> v2.** Control words `screen` (mug) and `keyboard` (bottle) turned out to
occur in the training questions — 4 and 17 times — so they were not "absent"
parts. Replaced with `hinge` and `wheel`, both verified to occur zero times.

**v2 -> v3.** Two changes. `tip` was replaced with `blade` for the `stab`
condition: LASO's own stab questions say "blade" for both knife and scissors,
and `tip` occurs in 49 questions across five affordances while `blade` occurs in
8 within one. And the corpus was extended past hazard affordances to include
`contain`, `pour`, `listen` and `wear`, which is where the largest effect turned
out to be.

**Known limitation.** No minimum forbidden-region size: 14% of v3 rows have
regions under 20 points, some as small as 3. Shown not to drive the results —
restricting to >=20 or >=30 points moves the `contain` effect by less than 0.02.
