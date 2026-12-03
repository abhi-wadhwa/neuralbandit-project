# Exporting completed follow-up evidence

`scripts/export_followup_evidence.py` packages the recorded studies for release.
It does not train learners, select methods, rewrite provenance, or certify a new
rerun as the original evidence. Fresh reruns use the separate reproduction
instructions and output directories.

Run these commands from the matching source checkout or source archive, after
the complete study and independent audit have finished. Each output directory
must be new. A missing receipt, partial matrix, paused run, changed frozen input,
or stale analysis causes refusal before ZIP creation.

```powershell
uv run --frozen python scripts/export_followup_evidence.py v5 --output dist/release-evidence-v5
uv run --frozen python scripts/export_followup_evidence.py extension --output dist/release-evidence-extension
uv run --frozen python scripts/export_followup_evidence.py reference --output dist/release-evidence-reference
```

The V5 archive contains all 80 development and 160 confirmation runs (4 million
rounds). Its confirmation gate requires
`artifacts/optimization_v5_verification.json`; the development selection is
recomputed from its saved per-seed outcomes and checked against the selection
hash bound by the confirmation plan. Its raw hashes remain those recorded by
the frozen analyses. A positive result is not a release condition: a completed
negative result is equally exportable.

The extension archive requires all 600 runs (18 million rounds), final analysis,
and `artifacts/extension_v4_validation.json`. It binds the independent receipt
to all final analysis artifacts and those artifacts to all raw analyzer inputs.

The reference command requires all 100 runs (250 million rounds), a completed
sweep, full analysis, and
`artifacts/reference_v4_independent_validation.json` with a passed publication
gate. Progress-only receipts cannot satisfy it. It produces ten ZIPs, one per
method/environment combination, with ten seeds in each. The gate validates the
whole study before any shard is written. Every shard repeats the common plan,
analysis, execution amendment, bound backend validation/code records, and audit
receipt. Per-run execution provenance is retained. Operational checkpoint
backups are excluded. This audit applies to the recorded accelerated execution;
it is not a generic verifier for a new unaccelerated reference rerun.

The exporter includes the declared summaries, final checkpoints, resolved
configs, manifests, metrics, diagnostics when present, and execution provenance
when present. It includes the sweep index and supporting compact evidence.
Temporary checkpoints, stdout logs, and operational backups are not included.
Dataset and source-paper caches remain separately acquired inputs, with their
recorded hashes checked when the reference archive is exported.

ZIP data is streamed with DEFLATE level 1. Every payload has a SHA-256 and byte
count in `EVIDENCE_MANIFEST.json`; inputs are checked before packing and again
while writing. The exporter then rereads every ZIP member and verifies its hash.
Final `.zip` names appear only after all shards pass. A failed write can leave
`.part` files; these are not release assets. Use a new output directory to retry.
`export_receipt.json` lists final archive sizes and SHA-256 values. These archives
belong in GitHub release assets, not Git history.

An archive can be checked independently of the original workspace, without
loading checkpoint objects:

```powershell
python scripts/export_followup_evidence.py verify --archive dist/release-evidence-v5/neuralbandit-v5-optimization-raw-evidence.zip
```

Compare its whole-ZIP SHA-256 to the published release receipt as well. Extract
the verified archives into the matching source release root, preserving the
`runs/`, `artifacts/`, `configs/`, and `scripts/` paths. All ten reference shards
are needed for a full reference audit. Their common files are byte-identical.

The exporter tests exercise incomplete sweep/summary rejection, stale raw hash
rejection, missing provenance, post-validation mutation, unsafe paths, duplicate
ZIP entries, complete streaming/readback, and exclusion of operational files:

```powershell
uv run --frozen python -m pytest -q tests/test_followup_evidence.py
```
