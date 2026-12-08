# Report handoff

Verified information for revising the academic report. Detailed evidence: `docs/REMEDIATION_REPORT.md`.

## File map
| Need | File |
|---|---|
| Overview, usage | `README.md` |
| Method (incl. corrected protocol, diagnostics) | `docs/METHODOLOGY.md` |
| All numbers, three evidence layers | `docs/EXPERIMENT_RESULTS.md`, `results/*.csv`, `results/followup/*.csv` |
| What was fixed / what remains | `docs/REMEDIATION_REPORT.md` |
| Review that triggered the work | `docs/INDEPENDENT_REVIEW.md` |
| Reproducibility, data, license | `docs/REPRODUCIBILITY.md`, `docs/DATA_AND_CHECKPOINTS.md`, `docs/LICENSE_DECISION.md` |
| Figures | `docs/figures/` (original 5), `results/figures/` (new 8) |

## Keep three things separate in the report
1. **Original study** (180 runs): unseeded init, checkpoint chosen over all epochs. Numbers unchanged.
2. **Diagnostics of that study**: collapse, threshold sensitivity, carpet.
3. **Exploratory follow-up** (36 runs, corrected protocol, 4 hand-picked categories, β = 1 only).

## Safe headline claims (verified)
1. Conv AE / β-VAEs trained on normal images only reach mean image AUROC ≈ 0.77 on MVTec AD (15 categories, 3 seeds).
2. β ≤ 1 shows no benefit over a plain AE; β = 4 is worse (post-hoc paired Wilcoxon p ≈ 0.008). The *reason* for β = 4 is confounded by
   collapse (KL < 1 nat in 12/45 runs) and by selection during warm-up (10/45 runs); do not attribute it to KL regularisation.
3. Category dominates model; carpet is below chance for every model, and its normal test images are brighter than the development images
   (AUC 0.91); the score tracks brightness/texture energy (ρ ≈ 0.7–0.9). Describe this as *consistent with* a shift, not as a proven cause.
4. 95th-percentile calibration gives FPR far above 5 % in several categories (leather ≈ 0.84): calibration-to-test shift, not percentile choice;
   p90/p99 do not repair it. Calibration provides no guarantee on test FPR.
5. Corrected protocol: seeding verified bit-reproducible on CPU and MPS; post-warm-up selection and free bits are implemented and unit-tested.
6. In the exploratory follow-up, neither post-warm-up selection nor free bits (λ = 0.1) improved mean AUROC (A 0.747, B 0.702, C 0.701);
   free bits did not reduce collapse. These are negative results from a small, post-hoc-chosen sample.

## Do NOT claim
* That free bits, post-warm-up selection or VAE regularisation improves detection (not shown), or that free bits "fixes" collapse.
* That tile/wood VAE results are successes (collapsed models); that bottle is collapsed (active-unit heuristic misleads there).
* That β = 4 is worse *because of* KL regularisation; that carpet is *caused by* brightness (untested); that percentile calibration controls FPR.
* That the 180 original results were regenerated or are reproducible from code (they used unseeded initialisation).
* That the follow-up is confirmatory, or that its categories were chosen independently of the original results.
* Anything from the old slides/`legacy/` (excluded; 25-epoch single-seed numbers); Mahalanobis/SSIM/hybrid scoring (not implemented).

## Still to do by the authors
* Review the AI-assistance disclosure for accuracy and **choose a license** (not decided here).
* Decide whether to commit/push (nothing has been committed or pushed; `legacy/` removal is staged in git's index only).
* Open questions: when/why `top1` was chosen as primary; why leather and carpet test-normal images differ from training images; whether a
  brightness-robust preprocessing is in scope (would need a protocol fixed *before* looking at test results).
