# Final course submission

**Project:** Revisiting Reward Learning in Neural Bandit Committees

**Author:** Abhi Wadhwa

**Paper + GitHub deadline supplied:** December 1

**Presentation deadline supplied:** December 14

**Final consolidation:** December 8, 2026

This checklist uses the assignment text supplied in the conversation. No separate instructor scoring rubric was supplied. Consolidation on December 8 does not establish an on-time December 1 submission, and publishing this repository does not submit anything to the course portal.

## Deliverables

- [Main paper](submission/paper.pdf): eight pages, including references, ACM `sigconf` two-column format.
- [Supplement](submission/supplement.pdf): detailed methods, ablations, diagnostics, and exploratory class-balance analysis.
- [Presentation](submission/presentation.pdf): sixteen slides; [speaker notes and technical Q&A](presentation/SPEAKER_NOTES.md).
- [Live demonstration](presentation/demo.py), [walkthrough](docs/CODE_WALKTHROUGH.md), and [backup](presentation/DEMO_BACKUP.md).
- [Locked environment](uv.lock), [research code](src/neuralbandit/), [tests](tests/), [frozen configurations](configs/), and [reproduction guides](docs/FOLLOWUP_REPRODUCTION.md).
- [Checksums and build receipts](submission/), with raw evidence in the existing `submission-v1` release of this same repository.

## Requirement-to-evidence checklist

| Supplied requirement | Where to assess it | Evidence / qualification |
|---|---|---|
| Reproduce the selected paper | Main §§2, 4–5.1; reproduction contract | Full 100-run historical reference, 250M rounds; original neural advantage not reproduced. |
| Identify a limitation or research gap | Main §§1, 3, 6–7 | Selected feedback, gradient weighting, fitting, and committee cost; assumptions and source ambiguities explicit. |
| Algorithmic extension using deep learning and/or LLMs | Main §3, Equations 2–10; `agents/neuralbandit.py` | Unweighted neural reward fitting under the original selector; normalized IPS, loss, bias and architecture controls. An LLM is not required by “and/or.” Established regression update. |
| Original versus proposed comparison | Main §5.3, direct comparison tables | 600 paired runs on six tasks; historical and matched-extension NB2 settings distinguished. |
| Strong baselines | Main §§2, 4–5 | LinUCB; historical Banditron and linear Thompson sampling; matched conditional, marginal and normalized neural controls. Modern neural comparators and tuned forgetting controls remain gaps. |
| Rigorous experimental evaluation | Main §4.3 and §5; archived analyses | Fresh confirmation seeds, paired worlds, declared endpoints, whole-seed intervals, exact sign tests, separate Holm families; adverse results retained. |
| Ablation studies and analysis | Main §§3.3, 5–6; supplement | Weighting × loss × hidden-bias factorial; normalized scale control; fixed-feedback diagnostics; independent committee-size selection/confirmation. |
| Discuss limitations and future work | Main §7; final review | Novelty, reconstruction uncertainty, task scope, tuning, uncertainty, mechanism and runtime limits. |
| Reproducible GitHub code | README; reproduction guides; release evidence | Locked Python 3.12, deterministic streams, manifests, checkpoints, raw archives, archived/fresh routes. Fresh smoke/demo verified on Mac; full matrix not rerun there. |
| ACM WWW format, 6–8 pages | `paper/main.tex`; final paper | ACM `acmart` `sigconf`; eight pages including references. Course formatting, not certification against a particular WWW track's current rules. |
| Presentation: problem and motivation | Slides 2–4 | Partial-feedback recommendation problem → original committee → reward-fitting gap. |
| Presentation: technical contribution and results | Slides 5–13 | Update targets, design, reproduction, comparisons, diagnostics, parameter tradeoff and negative findings. |
| Live demo or code walkthrough | Slide 15; demo; walkthrough | Six trace-verified software runs; reproducible command and backup. |
| Questions and discussion | Slide 16; speaker notes | Questions on novelty, IPS, inference, baselines, fidelity and limitations. |

## Honest readiness assessment

The package provides an implemented and evaluated extension, a completed reconstruction attempt, ablations, and executable artifacts. The original-method comparison and linear baselines are substantive. The evidence supports a bounded empirical contribution; ordinary unweighted fitting and smaller committees are established ideas. Modern neural baselines, development-only matched tuning, additional real datasets, and stronger mechanism isolation would strengthen a future WWW submission.

The repository is private. Its owner has access; no grader collaborator is configured in the observed repository. Give the intended grader access through GitHub or supply the downloadable package through the course's accepted channel. No email, invitation, or course-portal submission was sent as part of finalization.
