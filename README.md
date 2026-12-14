# Revisiting Reward Learning in Neural Bandit Committees

**Abhi Wadhwa · Deep Learning final project · December 2026**

One repository containing the paper, experiments, evidence, presentation, and runnable demonstration for a reproduction and extension of [Allesiardo, Féraud, and Bouneffouf (2014)](https://arxiv.org/abs/1409.8191).

**Read the [final paper](submission/paper.pdf), [supplement](submission/supplement.pdf), and [presentation](submission/presentation.pdf).** The named manuscript uses the ACM `sigconf` two-column format and is eight pages, including references. The presentation has sixteen slides, with [timed speaker notes and Q&A](presentation/SPEAKER_NOTES.md) and a [demo backup](presentation/DEMO_BACKUP.md).

For the five-minute class talk, the self-paced Mac presenter, chaptered videos, speaker guide, five-slide deck, and editable sources are together in the [class presentation folder](class-presentation/).

The [submission checklist](SUBMISSION.md) maps every supplied assignment requirement to its implementation, manuscript location, and evidence. [Final validation](submission/final_validation.json) records checks actually executed for this revision. This is a course research artifact; the results do not establish general algorithmic superiority or guarantee a grade or conference acceptance.

## Research question and answer

Can changing the reward update improve the original neural committee, and can a smaller committee reduce its parameter cost?

The original method samples a reward predictor with EXP3 and selects an action with epsilon-greedy exploration. The extension keeps those mechanisms and replaces inverse-propensity-scaled network updates with unweighted selected-action squared-error updates. Matched normalized-weight, loss, and bias controls help distinguish the change from a simple global step-size adjustment. A separate study tests reducing the committee from fifteen members to three.

- **Reproduction:** 100 historical CoverType runs completed. NB2's stationary final-window accuracy is 63.17%, against the source's rounded 76%. LinUCB reaches 72.06%, against 72%. The neural advantage was **not reproduced** under the disclosed reconstruction choices.
- **Direct comparison:** 600 runs across six tasks. UNW beats matched conditional-update NB2 in every seed of each task. The primary irregular-stream pseudo-regret reduction is **22.36%**, with a paired 95% interval of **[815.17, 1,036.06]** for the absolute benefit and 20/20 wins.
- **Failure boundaries:** LinUCB wins five of six tasks. On changing CoverType, UNW makes **5.73% more mistakes than marginal IPS**. Historical and matched-extension settings are different comparisons.
- **Efficiency:** three members use **86.19% fewer trainable reward weights**. The observed 4.44% regret reduction **fails the declared superiority rule** (sign p = .109375); it is not an equivalence or noninferiority finding.

The complete scientific matrices contain **1,300 runs / 279.2 million online rounds**. These are previously completed experiments; December 8 validation reruns software checks and the demonstration, not the full matrix. Synthetic pseudo-regret and real-data classification mistakes are separate endpoints. Ordinary unweighted regression is established practice; the contribution is the controlled extension study and its documented limits.

## Install and run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the repository root. `uv` selects Python 3.12 using the committed lockfile. The recorded final validation uses uv 0.13.10.

```sh
uv sync --frozen --extra oracle
uv run --frozen --extra oracle pytest -q
uv run --frozen ruff check src tests scripts paper/*.py presentation/*.py
uv run --frozen python scripts/reproduce_submission.py smoke --output runs/my_smoke --jobs 1
uv run --frozen python presentation/demo.py
```

The optional `oracle` extra supplies the independent PyTorch gradient check. Without it, use `uv sync --frozen`; the online algorithms use NumPy float64 analytic gradients. Initial installation needs network access; synthetic smoke/demo execution then works offline. Choose a new output directory for each run. The demo exercises six 1,000-round runs of matched NB2, full UNW, and compact UNW; it is a software demonstration, not additional statistical evidence.

The December 8 local validation passed **195 tests**, Ruff, **36 separate reference-checker fixtures**, a fresh four-run smoke, and the six-run trace-verified demo. Test logs and receipts are linked in [submission/](submission/). The research source and frozen experiment configurations were preserved.

## Reproduce the results

There are two routes: reanalyze released raw observations, or execute the frozen experiments afresh.

1. [V3 instructions](docs/SUBMISSION_REPRODUCTION.md): archived confirmation reanalysis, a portable compact check, and the full fresh development/confirmation route.
2. [V4, V5, and historical-reference instructions](docs/FOLLOWUP_REPRODUCTION.md): exact commands, matrix sizes, data preparation, archived and fresh routes.
3. [Evidence map](paper/EVIDENCE.md), [reconstruction contract](docs/reproduction_contract.md), and [deviations](docs/deviations.md): claim-to-artifact links and interpretation choices.

Raw observations are thirteen checksummed assets in the preserved [scientific evidence release `submission-v1`](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/submission-v1), rather than large Git blobs. Its [manifest](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/release_manifest.json) and [SHA-256 list](https://github.com/abhi-wadhwa/neuralbandit-project/releases/download/submission-v1/SHA256SUMS.txt) identify the archives. The named final documents are in this checkout and the [course final release](https://github.com/abhi-wadhwa/neuralbandit-project/releases/tag/course-final-2026-12-08). Older anonymous PDFs remain historical evidence.

CoverType is downloaded explicitly; no private dataset or credential is required. Data preparation, attribution, calibration exclusions, and distinct reference preprocessing are documented in the reproduction guides. Learners receive only contexts and chosen-action rewards; unchosen rewards and hidden means remain evaluator-only.

## Build the paper and slides

With TeX Live/MacTeX including `acmart`, Beamer, XeLaTeX, and `latexmk`, plus Poppler tools on your PATH:

```sh
python3 scripts/build_submission.py --output submission
```

This builds all three PDFs from included numerical assets, checks page count, embedded fonts, unresolved references, and unfinished text, and writes a standalone LaTeX ZIP, source hashes, and checksums. It performs no training. Review the rendered pages after changing the manuscript. The final documents have been inspected page by page; [the validation receipt](submission/final_validation.json) binds that inspection to their hashes. [Paper](paper/main.tex), [supplement](paper/supplement.tex), and [slide sources](presentation/main.tex) are editable.

## Code walkthrough and boundaries

Start with the [walkthrough](docs/CODE_WALKTHROUGH.md), then the [algorithm notes](docs/algorithm_notes.md). The project includes NB1/2/3, alternative reward weights/selectors, LinUCB, discounted LinUCB, linear Thompson sampling, and Banditron. An implemented method is not necessarily an evaluated comparator in every study.

The core limits are limited algorithmic novelty, one real dataset, artificial label changes, no evaluated modern neural confidence/posterior baseline, and no tuned forgetting baseline in the main comparison. Runtime was measured on shared hardware. The full experiment matrix was not rerun on this Mac. These limits and future experiments are explicit in the paper and [final review](paper/reviews/07_final_course_review.md).

The repository remains **private**. A grader must have access to read it and download release assets; no external reviewer access is claimed. Earlier validation and delivery history is preserved in [PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).
