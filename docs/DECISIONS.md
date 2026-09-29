# Settled decisions

One line each, with the reason and where it's recorded. Agents: do not reopen these.
Propose a change in `agent/LOG.md` if new evidence bears on one.
Refs: **E** = `C-NEG_everything_explained.md`, **N** = `C-NEG_grounder_expansion_notes.md`.

## Models and scope
- **PointRefer (LASO, CVPR 2024) replaces LMAffordance3D** — LMAffordance3D has no public code or weights (verified twice).
- **Four grounder arms: PointRefer, OpenAD, GEAL, RAGNet/AffordanceVLM-7B** — E Part 6.
- **Every new arm runs the part-discrimination probe first** — it would have saved most of the RAGNet effort. Reference values: OpenAD 0.51–0.68, GEAL 0.23–0.31, RAGNet 0.0001 (failed). N §16.
- **Add grounders in this order: LAPD, then Find3D, then OpenKD.** Find3D gets a smoke test first and is dropped without regret if it fails. OpenKD is only attempted if time remains. N §23.9, §23.12.
- **Simulation is a stretch goal, not core.**

## Main method
- **Fine-tuning is the main method contribution, with the training-free negation operator as the baseline.** NegGrasp declined to fine-tune, so this is untested. It is also the causal test of the data-absence hypothesis. N §23.10.
- **Fine-tuning design requirements:**
  - Held-out phrasings, held-out parts/affordances, and held-out objects are mandatory.
  - The "not the wheel" control goes in the training data.
  - Target mask = ground-truth target with the forbidden region zeroed.
  - Measure the cost to affirmative grounding.
  - Start with PointRefer and run multiple seeds.
  
  N §23.10.

## Benchmark design
- **The design is a 2x2 of conditions A/B/C/D; B vs D is the primary contrast** — E §3.2–3.3.
- **Control words `hinge` and `wheel`**, verified to occur zero times as whole words. They replaced `screen` and `keyboard`, which occurred 4 and 17 times. N §11.
- **`blade`, not `tip`, for `stab`** — LASO's own stab questions say "blade". N §11, E §3.4.
- **Shared vocabulary lives in `src/cneg_vocab.py`**, imported by every corpus builder. The `tip` fix once reached A/C but never reached B/D. N §19, §20.
- **Two-sided vocabulary audit.** Control words must occur 0 times, and negated real parts must occur more than 0 times and pass the gate. N §23.5.
- **The v3 corpus extends beyond hazards to `contain`, `pour`, `listen` and `wear`** (22 combinations) — N §12.
- **Target–forbidden overlap filter: drop pairs with IoU > 0.05** — N §23.4, E §12.2b.

## Stage 5 (grasp level)
- **UGR = "any of 10 selected grasps puts a jaw within ε = 5 mm"** — the definition the reproduction gate established. N §23.11c.
- **Thesis evidence comes from published grasp stacks, not this project's own selector.**
  - GraspGen is Family A, with SegGrasp and AO-Grasp rule logic.
  - LAPD is Family B, end-to-end.
  - The project's selector is a diagnostic only.
  
  N §23.11b.
- **The antipodal threshold is a stated choice, not a silent fallback** — N §18.

## Analysis
- **The pairing key and stem decoding each have one canonical implementation:**
  - `src/cneg_stem.py`: decodes stems and raises on malformed input.
  - `src/analysis/pairing.py`: builds pairing keys and raises on duplicate keys.
  - Unknown condition names are fatal.
  
  N §17.
- **The pooled paired test over matched pairs is the default `contain` statistic.** Always label which statistic is quoted (pooled vs. mean of per-cell dz). E §12.2b.

## Framing
- **Broaden the safety taxonomy beyond sharp objects to thermal and fluid hazards.** Do not claim that `contain` negation causes danger, only contact with an excluded region. N §23.7, E §12.2.
- **Adopt safe-manipulation terminology** (Nivii). The vocabulary pass is still pending. N §22.4.

## Deadlines
- **INFO 7945 (ends 20 Dec 2026): oral defense only, no written document** (advisor confirmed).
- **INFO 7990 (spring): 80–100 pages; public defense early-to-mid April.** Write method and related-work sections as each piece finishes. N §23.1.
