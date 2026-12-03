# Submission assessment and revision assignments

Reviewed December 2, 2026. These are three internal agent reviews and my synthesis for the authors, not external peer reviews, an instructor's grade, or a conference decision. The assessed PDF is `paper/neuralbandit_submission_draft.pdf`, SHA-256 `870f06b3bfc8ffce23dd90711dc4bd3ef47d01962fbad5ae0dca43de1f725c44`.

## Verdict and grade

**Not yet ready as a completed submission satisfying the full assignment. My provisional grade is 73/100.** The manuscript is a strong review draft, and the completed narrow experiment is credible. The largest deductions concern the uncompleted original benchmark, incomplete direct original-versus-extension evidence, and artifact portability. Formatting is already adequate. Author metadata was explicitly deferred and is not penalized.

The individual reviewers gave 75, 72 and 74 out of 100. Their scores are advisory judgments from different perspectives; they are not independent samples of an instructor's grading. My rubric below is an explicit interpretation of the supplied assignment, because no official numerical rubric was provided.

| Assignment component | Score | Reason |
|---|---:|---|
| Original implementation and reproduction | 13/25 | Mechanism and interpretation contract exist; the original main experimental benchmark is uncompleted |
| Research gap and meaningful extension | 14/20 | Clear weighting intervention and supported benefit; limited established novelty and generality |
| Experimental evaluation and ablations | 20/25 | Full factorial and fresh paired confirmation; missing direct original comparison and broader task/baseline coverage |
| Theory and statistical validity | 14/15 | Core derivations and reported inferential calculations check out; a few mechanism statements overreach |
| Reproducible project delivery | 7/10 | Strong local traceability; original-machine paths and incomplete release workflow remain |
| Writing and required paper format | 5/5 | Readable seven-page draft with equations, algorithm, tables, figure, references and candid limitations |
| **Total** | **73/100** | Substantive completion limits the score |

For a full WWW-style research paper, my present recommendation is **reject / substantial revision**. This is a quality assessment, not a prediction of a committee vote or a deadline check. The [official reviewer guidance](https://www2027.thewebconf.org/reviewer-guidelines/) emphasizes delivered contributions, appropriate comparisons, evidence, and limitations. The [research-track scope](https://www2027.thewebconf.org/research-track-papers/) also requires a clear Web-related research contribution. Merely typesetting a generic bandit study in ACM format does not establish that contribution. A valuable diagnosis or negative result can meet research standards; a new theorem or a win over every baseline is not automatically required.

## Reviews assigned and completed

| Review | Scope | Main finding |
|---|---|---|
| [1. Theory and novelty](01_theory_novelty.md) | Estimator targets, mathematical arguments, mechanism claims and contribution | No fatal derivation error found; strengthen positioning and narrow two causal interpretations |
| [2. Experiments and statistics](02_experiments_statistics.md) | Protocols, comparisons, inferential calculations and validity | Numerical comparisons reproduce; original reproduction and direct NB2 comparison remain missing |
| [3. Submission and reproducibility](03_submission_reproducibility.md) | Paper layout, packages, release usability and assignment compliance | PDF/source package is usable; research reanalysis is not yet portable and the combined project release is incomplete |

Each report contains concrete concerns, locations, owners and acceptance criteria. The reviews did not change the paper, scientific source, frozen protocols or recorded experiments. The statistical reviewer performed read-only reanalysis of existing per-seed results.

## What the review verified

The statistical reviewer independently recomputed all 20 reported paired regret/reward comparisons from the 160 confirmation observations, without importing the project's inference helpers. Paired means, bootstrap intervals, win counts, exact sign tests and all nine Holm-adjusted secondary tests agree. The largest mean/interval discrepancy was 5.7e-14. This supports the calculations from the recorded per-seed table; it is not a new raw-checkpoint audit or an external replication.

The theory review checked the IPS/normalized/unweighted target identities, the marginalization argument, BCE/4 scaling, the bias-free parity restriction and the local logit-Jacobian expression. No central mathematical error was identified.

The existing publication validation records seven visually reviewed pages and identical page renders from a freshly extracted LaTeX ZIP. That establishes typesetting portability. It does not establish portability of the scientific experiment and analysis workflow.

## Highest-priority revision assignments

These are the recommended implementation assignments following the completed reviews. They have not been executed as new experiments during this review.

| Order | Owner role | Deliverable | Acceptance criterion |
|---|---|---|---|
| 1 | Reproduction lead | Complete the source-paper benchmark attempt | Source settings, preprocessing, source-comparable metrics, completed run coverage, reproduced curves, and an explicit success/partial-success/failure assessment |
| 2 | Evaluation lead | Direct original NB2 versus final intervention comparison | Conditional NB2, marginal IPS, normalized IPS, UNW and LinUCB evaluated on a common declared protocol with paired effects; original reference settings distinguished from matched extension settings |
| 3 | Artifact engineer | Portable research reanalysis and reproduction | Exact commands work from an unrelated root with the original workspace inaccessible, without altering historical frozen evidence |
| 4 | Release owner | One consistent manuscript/code release | Reviewer-accessible repository or course-accessible package, pinned scientific version, final manuscript, data instructions, dependency lock and a tested result-generation entry point |
| 5 | Theory/literature reviewer | Sharper contribution and related work | Explicit distinction from existing unweighted regression, practical bandit baselines and misspecification work; no unsupported novelty claim |
| 6 | Paper editor | Correct scope and improve interpretation | Resolve the wording changes below, add a compact reference-versus-extension settings table, then recheck all pages |

Items 1–4 address the most consequential assignment gaps. The highest return comes from completing the original comparison and making the project usable by a reviewer, rather than adding more decorative prose or a larger network. Completing an honest failed reproduction is valuable; merely leaving the reference experiment unrun is different.

### Reproduction and direct comparison

Use `docs/reproduction_contract.md` as the fidelity contract and inspect/profile `configs/reference.yaml` before committing compute. That full configured matrix contains 250 million rounds; the short synthetic run time is not a reliable estimate for this work. The source's approximately 2.5-million-round horizon is inferred from a figure. Its classifier-based comparator must remain distinct from the synthetic dynamic-oracle pseudo-regret. Do not treat a constant 93% classifier accuracy as access to the original classifier's predictions.

For the extension contrast, fix algorithm settings and the comparison family before new outcomes. A new confirmatory claim after adaptive development should use an untouched cohort. A clearly labeled post-hoc original-NB2 addition on existing streams can still be informative; it must not be presented as part of the original predeclared confirmation. Reporting corrections and deterministic reanalysis do not require new seeds. Preserve the original frozen results either way.

### Portable artifacts

The portability concern is concrete static evidence, not a fresh-machine failure we executed. `analyze_v3_study.py` reopens literal absolute paths in the stored selection and checks that selection's original byte hash. Regenerating the selection elsewhere changes those provenance bytes; the existing freeze script refuses to overwrite its shipped fixed paths. The publication extractor also expects the original results/run directories. The historical oracle recipe requires Git history absent from the code ZIP.

Provide two explicit routes: verification/reanalysis of archived original evidence with a controlled root mapping and unchanged recorded hashes, and fresh reproduction with a new provenance manifest tied to the same scientific settings. Compare fresh scientific results using declared tolerances; elapsed times and machine-specific metadata need not match byte-for-byte. Keep the historical checker and frozen records intact. Test the route under a different root while preventing fallback to the current workspace.

The research ZIP predates the finished manuscript; the LaTeX ZIP contains the paper but not the learner code/checkpoints. A release index should join these deliverables and clearly state which raw artifacts are included or regenerated. No verified repository URL is supplied by the current local project. Publishing or granting access remains an actual release task, not something the review claims to have done.

## Immediate manuscript fixes without new experiments

1. Replace “Table 5 rejects a saturation-only explanation” with: **“Eliminating the measured extreme-output saturation did not reproduce UNW's improvement.”** The observations are sparse output snapshots at a strict threshold; they do not rule out hidden saturation or attenuation between snapshots.
2. Replace “exposing the parity limitation's larger relevance” with: **“The larger hidden-bias gain is consistent with greater representational demands, but this probe does not isolate parity from optimization.”** The theorem is valid; this causal attribution is not established by the probe.
3. Rename Table 5's “Brier” column **“Prediction MSE”** or **“Brier excess.”** It measures error to conditional means, not the full Brier score against realized Bernoulli outcomes.
4. Say the development rule **selected the lowest-regret candidate**. Simplicity describes the selected configuration; it was not an additional selection objective.
5. Add one compact settings table separating source benchmark, earlier estimator cohort, development and confirmation. Preserve the cohort boundaries and all adverse results.

## What would most strengthen a research submission

After the assignment blockers, prioritize one focused mechanism/generalization study rather than many loosely connected additions. Cross logging concentration and realizable/misspecified teachers while holding selected-feedback data, initialization, tuning opportunities and update budget fixed. Compare unweighted and normalized-IPS learning across an explicitly shared step-size budget. Vary nonlinearity independently of drift; currently the stationary family stays in the easier regime. Add a real task and an appropriate modern neural baseline with a justified validation budget. Report all planned outcomes, including failures.

The primary outcome should remain the declared paired cumulative pseudo-regret or the appropriate real-data metric. Useful secondary diagnostics are prediction MSE, actual function change per update, update-tail quantiles, and predeclared post-change recovery windows. Isolated compute measurements require a stated machine and timing protocol; the current shared-worker seconds support only a qualified timing description.

A particularly useful diagnostic is the forced uniform-exploration component. For `p(a) = (1-epsilon) rho(a) + epsilon/K`, expected instantaneous regret equals the greedy-mixture component plus `epsilon/K * sum_a(max_b mu(b) - mu(a))`. Report this as a diagnostic alongside unchanged total regret. It is not a pathwise lower bound on every realized action sequence, and it does not establish that exploration explains the LinUCB gap.

Losing to LinUCB should remain visible. The scientific question is where the modification helps, why the evidence supports that conclusion, and where it fails. Adding an LLM, renaming the algorithm, or selecting only favorable datasets would not resolve the current concerns.

## Final readiness gate

Call the course submission complete when the original reproduction attempt is actually evaluated, the extension is compared directly with the original under a clear contract, and a reviewer can access and run the delivered project. Correct the scoped claims and rebuild the manuscript. If those research tasks cannot be completed, the honest deliverable is a partial reproduction with a supported synthetic extension, and the grade should reflect that limitation. Stronger WWW readiness additionally depends on a well-positioned contribution and evidence of significance beyond this fixed setting.
