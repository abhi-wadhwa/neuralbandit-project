# Internal review 3: submission, presentation and reproducibility

Reviewed December 2, 2026. This is an internal coding-agent review, not an external peer-review decision. I read the manuscript and artifact documentation, inspected the contents of both ZIP archives, inspected reproduction scripts as text, and visually inspected rendered pages 1, 5 and 7. I did not rerun the experiments, install dependencies, or execute a fresh-machine reproduction.

## Recommendation and provisional grade

**Do not call this a completed submission yet.** It is a strong, readable draft of a careful empirical investigation, but the assignment explicitly asks for reproduction of the original main results and a reproducible GitHub project. Those deliverables are not established by the current paper/package. The principal gap is scientific and operational, rather than LaTeX polish.

My provisional course grade is **74/100**, with an approximate 70–80 range depending on the instructor's weighting. This is my illustrative grading, not an official rubric or forecast: original reproduction 15/25; extension 13/20; evaluation and ablations 21/25; artifact delivery 11/15; writing and presentation 14/15. The author/affiliation placeholders are deliberately deferred and do not lower this score. As a hypothetical WWW research-track reviewer I would recommend **reject in its current form / substantial further work**, primarily for limited established novelty, incomplete reproduction, narrow empirical scope and untested artifact portability. This is not a statement about a particular year's official review criteria.

The paper does not need to beat LinUCB in order to make a valid contribution. A well-supported negative finding or careful replication can be useful. The difficulty is that the present assignment and the manuscript's intended research contribution still require stronger evidence of what was reproduced, what is new, and where the conclusions apply.

## Strengths to retain

- The seven-page artifact is professionally laid out. The inspected pages have readable tables, equations, figure labels and references. The two learning-curve panels make LinUCB's remaining advantage visible. The local validation record reports all seven pages reviewed, 19 embedded fonts and a matching render from a freshly extracted LaTeX ZIP.
- The scope is unusually candid: Section 2.2 explicitly distinguishes algorithm reimplementation from original experimental reproduction; Section 7 states the missing direct original-versus-selected comparison. The abstract does not hide LinUCB's advantage.
- The reader can follow the investigation from a fixed update change to the full factorial and held-out results, then to exploratory diagnostics. Six tables, one learning-curve figure and nine references are sufficient to make the current narrow study legible.
- Source snapshots, a lockfile, input hashes, frozen selection records, individual-seed evidence and documented cohort boundaries are substantial reproducibility assets. The code-release manifest records 160 tests, 273 exact archive-file checks and a 10-round extracted-wheel smoke test. These are useful engineering checks, although they do not amount to reproducing the paper on a new machine.
- The current captions distinguish sample SD from confidence intervals, timing under shared CPU load from isolated benchmarks, and fixed-log ridge from online LinUCB. Preserve those distinctions when simplifying the narrative.

## Major findings

### R3-1 — Required original experimental reproduction remains incomplete

**Severity: submission blocker for full compliance with the supplied assignment.** Section 2.2 says that the reference-length CoverType experiment is not completed. The current experimental tables predominantly concern two synthetic families at 20,000 rounds, with rates and exploration settings that differ from the original reference settings. Neither a functioning CoverType loader nor a large count of synthetic runs substitutes for the original paper's main experiment.

**Revision:** produce an explicit original-result reproduction table/figure with the original task, preprocessing, stream protocol, metrics and declared deviations. Report mismatch as a result if it occurs. Do not make the synthetic pseudo-regret comparator look interchangeable with the source paper's classifier-based metric. If time does not permit this work, submit the project honestly as an incomplete reproduction and expect the corresponding grading deduction; writing cannot resolve the missing experiment.

**Acceptance:** a reader can identify the exact original result being reproduced, see the matched protocol and numerical outcome, and trace it to a completed run manifest. The conclusion states whether reproduction succeeded, partially succeeded or failed, with reasons.

### R3-2 — Fresh-machine reanalysis is not yet a complete operational workflow

**Severity: high; concrete artifact usability issue identified by static inspection.** The documentation says to use new output directories, but several tools assume the original machine's provenance and locations:

- `artifacts/development_v3_analysis/selection.json` stores absolute paths beginning with `C:\Users\abhim\Documents\neuralbandit-project\...`.
- `scripts/analyze_v3_study.py`, around lines 225–227, reopens those exact paths to validate development provenance. Around line 258, final analysis also requires the selection file's original byte hash.
- A selection regenerated on a different machine/path will have different provenance bytes. The supplied `scripts/freeze_v3_confirmation.py` writes fixed config/document/record paths and refuses to overwrite them; these frozen files already ship in the research archive. It is not a documented general relocation utility.
- `paper/make_assets.py` reads the original analysis directories and explicitly loads `runs/confirmation_v3/<run_id>/checkpoint.pt`. It does not accept the `runs/reproduced_confirmation_v3` path used by the runbook.
- The historical oracle instructions in `docs/v3_environment_audit.md` use `git worktree` at an earlier commit. The research ZIP contains no Git history. It does retain the historical committee file, which is useful, but there is no complete archive-only recipe assembling the historical dependency set.

These are not evidence that the reported numerical results are wrong. They show that local integrity verification and fresh-machine reproduction are different achievements. I did not execute the failure path; the dependency on missing paths and incompatible selection hashes is visible in the code.

**Revision:** add a separate, versioned reproduction workflow that preserves the original frozen records and checks scientific identities while allowing a new artifact root and a new reproduction manifest. Do not weaken or silently bypass historical checks. Give the publication-asset extractor explicit analysis/run-root inputs. Provide an archive-only historical diagnostic recipe or make the necessary Git history accessible.

**Acceptance:** from an unrelated temporary root, with the original `C:\Users\abhim` files unavailable, an independent reviewer can follow exact commands to install locked dependencies, run a small smoke check, regenerate the declared online results, perform final analysis and regenerate manuscript tables/figures. Numerical results must agree within declared tolerances; system-dependent timing need not be bitwise identical. Record what was actually tested, the platform and resource use. Repairing this workflow does not require inventing a new scientific cohort for the existing results.

### R3-3 — The delivered manuscript and research code are separate, incomplete submission packages

**Severity: high for the GitHub/project deliverable.** The LaTeX archive has 29 entries and is self-contained for typesetting. The 384-entry research archive is roughly 28 MB and contains only `paper/outline.md` under its paper directory; it predates the final manuscript. It contains no raw online checkpoints. The manuscript ZIP likewise contains no learner source or full raw evidence. The local repository has no configured remote, and the paper provides no verified accessible repository URL. This does not prove that no copy exists elsewhere; it means no reviewable public/private course-accessible repository is supplied here.

**Revision:** prepare one consistent release index linking the final PDF, source, scientific code, pinned revision and a minimal reproducibility guide. Supply raw evidence as a checksummed companion artifact where practical, or provide a fully tested regeneration route. Author metadata remains a deferred preference, not a research defect. Do not describe the LaTeX ZIP alone as the reproducible GitHub project.

**Acceptance:** a reviewer with only the submitted URL/archive can obtain the intended code and paper, identify the exact scientific version, reproduce at least a compact result without private filesystem paths, and find clear directions for the full study. Historical artifacts remain explicitly versioned. All links resolve with the access permissions expected by the course/venue.

### R3-4 — The narrative needs a sharper account of why this matters beyond this committee

**Severity: major for a WWW-style research submission; moderate for the course project.** The introduction gives a reasonable general connection to exposed feedback in recommendation, but all current confirmation evidence concerns the synthetic generator. The related-work discussion cites nine works overall, with the most recent entries from 2020. It names relevant neural approaches but does not yet position the empirical finding against a focused review of reward-loss weighting, misspecified regression, neural-linear approaches, or newer practical neural-bandit evaluations.

The issue is not the citation count by itself or the absence of a production dataset by definition. The manuscript needs to explain what a reader learns that is not already an expected consequence of changing a weighted, poorly optimized sigmoid regressor. It should also identify the boundary of the result beyond one fixed architecture/rate bank.

**Revision:** add a concise related-work comparison stating which earlier methods already use unweighted selected-action fitting, what this committee study tests beyond them, and which mechanism remains unresolved. For stronger empirical scope, add a task justified before inspecting its outcomes, such as the original benchmark and a meaningful nonlinear or recommendation-style setting. Preserve adverse results instead of selecting a dataset on which the neural method wins.

**Acceptance:** the contribution paragraph identifies a concrete reproducible empirical finding, its distinction from prior practice, and its tested scope. Every stronger application claim is supported by an actual evaluation or is explicitly a motivation only.

## Editorial improvements that do not require new experiments

1. **Add a compact reproduction/extension contract.** Give readers one place comparing original reference settings, the earlier synthetic estimator cohort, and the new synthetic development/confirmation settings. Include task, horizon, exploration, rate bank, update weights and metric. This reduces the risk that Table 1 is mistaken for a successful original-paper replication.
2. **Replace process-heavy contribution language with the substantive finding.** Section 1 can lead with the contrast between unweighted fitting and normalized IPS, followed immediately by its limited scope and LinUCB result. State that candidate selection minimized regret; avoid wording that could imply an unrecorded simplicity-based selection rule.
3. **Use a small diagnostic evidence map.** A table with columns “hypothesis / comparison / observation / remaining ambiguity” would make Section 6's fixed-feedback, width and oracle probes easier to interpret. It can replace repeated caveats rather than consume an extra page.
4. **Move long lists of tool paths out of the main argument.** Section 8 should keep a short availability statement, version identity and reproducibility guarantees; the companion artifact guide can contain commands and path detail. Retain enough in the paper that it remains self-contained.
5. **Name the hardware if the timing claim is retained.** The text already discloses concurrent workers and diagnostic overhead. A CPU/platform identifier and a compact resource note would make the numerical time comparison more interpretable. A stronger efficiency claim would need a separate timing protocol; that is optional and not a prerequisite for the regret finding.
6. **Perform one final human claim audit.** Check that “original,” “reproduction,” “improves,” “uncertainty” and “robustness” always refer to the supported comparison. Do not remove the LinUCB row, relabel SD as a confidence interval, or describe the exploratory replay probe as a deployed online improvement.

## Suggested assignments and completion gates

| Owner role | Priority | Deliverable | Completion gate |
|---|---|---|---|
| Reproduction lead | P0 | Original-paper protocol/result comparison | Completed matching evidence and explicit success/failure assessment |
| Artifact engineer | P0 | Portable reanalysis and reproduction workflow | Successful test under a different root without original local artifacts |
| Release owner | P0 | Consistent code + manuscript release/index | Reviewer-accessible URL/archive with pinned scientific version and usable entry point |
| Literature/method reviewer | P1 | Focused related-work and contribution revision | Clear distinction from prior unweighted regression and neural baselines |
| Evaluation lead | P1 | Broader, predeclared task/baseline comparison | Same comparison contract, appropriate tuning split and all outcomes reported |
| Paper editor | P1 | Reproduction contract and diagnostic evidence map | Seven/eight-page readable draft with no stronger unsupported claims |

The fastest useful improvements are the explicit reproduction contract, complete release index and portable reanalysis instructions. They improve clarity and reviewability without pretending to fill missing experiments. The largest grade improvement comes from actually completing the original reproduction and the direct comparison required by the assignment.
