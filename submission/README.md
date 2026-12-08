# Final named course package

Use **paper.pdf**, **supplement.pdf**, and **presentation.pdf** in this directory. The anonymous `neuralbandit_submission_draft.pdf` elsewhere in the repository belongs to the preserved December 3 scientific release.

- [Paper](paper.pdf): eight ACM-format pages including references.
- [Supplement](supplement.pdf): six pages.
- [Presentation](presentation.pdf): sixteen slides, named author, December 14 talk.
- [Standalone LaTeX source](latex-source.zip): paper, supplement, slide sources, figures, generated tables, speaker notes, and backup.
- [Build receipt](build_validation.json), [final validation](final_validation.json), and [SHA-256 checksums](SHA256SUMS.txt).

Rebuild from the full repository with `python3 scripts/build_submission.py --output submission`. Build and checksum receipts are generated automatically. Visual approval and executed software validation are recorded separately in `final_validation.json`; rebuilding does not automatically renew that approval.

The full reproducible code and instructions are in the repository root. Raw scientific evidence remains in the `submission-v1` release of this same private repository. The `course-final-2026-12-08` release pins these named documents and the corresponding source snapshot. Graders need repository access or a course-approved copy of the package.
