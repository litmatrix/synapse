# Synapse

Autonomous literature-based discovery (LBD) agent for finding testable
hypotheses across disjoint biomedical literatures (Swanson's ABC model:
`A → B → C`).

Given an intervention `A` (e.g. a drug) and an endpoint `C` (e.g. a disease),
Synapse retrieves the two literatures separately, extracts normalized
biomedical entities, ranks bridging mediators `B`, and synthesizes a
cited, testable mechanistic hypothesis.

> Status: early development. All five biomedical pipeline stages are implemented
> and orchestrated through the `synapse run` CLI with resumable run state, cached
> reruns, budget caps, and JSON/Markdown dossiers. A Swanson benchmark and report
> harness is available through `synapse eval`, and a thin Streamlit dashboard
> displays stored runs, dossiers, bridges, provenance, and a local corpus tab.
> **Phase 2 local corpus mode** adds PDF/DOCX/Markdown/text upload, ingestion
> queueing, parsing with OCR fallback, grounded concept/claim extraction,
> document-concept-claim graphs, and PubMed-free local discovery for engineering
> and scientific documents. The shared universal graph layer detects
> deterministic communities and searches bounded, evidence-scored bridge paths
> across Stage 3 biomedical runs and local-corpus discovery. Pattern detectors
> surface evidence-backed contradictions, knowledge gaps, and cross-domain
> mechanism transfers in local discovery reports. Domain profiles declare
> scoring specs/thresholds and validation templates, support JSON/TOML profile
> loading and deep overrides, and drive generic structured-plan verification.
> A local **Library** adds typed collections/projects/reading lists, saved
> papers, tags, notes, and pipeline/local run links without changing discovery
> behavior. Completed pipeline and local discovery runs also persist canonical
> checksummed **audit bundles** (`audit_bundle.json`) with an offline verifier
> through `synapse audit`. A bounded **evidence trail** service and dashboard
> drill-down link claims, quotes, documents, and graph context with explicit
> verified/unverified/missing states.

## Architecture

```mermaid
flowchart LR
    User["CLI · Dashboard"] --> Runner["Pipeline runner<br/>cache · resume · cancel"]
    Config["Settings + Run config"] --> Runner

    subgraph Pipeline["6-stage pipeline<br/>(claim extraction optional)"]
        direction LR
        S1["Retrieve"] --> S2["Extract entities"] --> S2C["Extract claims<br/>optional"] --> S3["Score bridges"] --> S4["Synthesize"] --> S5["Dossier"]
    end

    Runner --> Pipeline
    Pipeline --> Sources["Literature APIs<br/>PubMed · PubTator3 · Europe PMC"]
    Pipeline --> LLM["LLM provider<br/>via LiteLLM"]
    Pipeline --> DB[("Database")]
    Pipeline --> Files["Dossier files<br/>JSON · Markdown"]

    User --> Local["Local corpus service<br/>upload · parse · extract · discover"]
    Local --> Ingest["PDF · DOCX · Markdown · text<br/>queue · OCR · references"]
    Ingest --> DB
    Local --> LLM
    Local --> LocalFiles["Local reports<br/>report.json · report.md"]
```

See [docs/architecture.md](docs/architecture.md) for the detailed architecture
diagram and stage-by-stage walkthrough.

## Requirements

- Python 3.11 (managed by [`uv`](https://docs.astral.sh/uv/))
- An LLM provider API key (for later stages and local-corpus extraction/synthesis; see `.env.example`)
- Optional: the `tesseract` binary for OCR fallback on scanned PDF pages
  (`pytesseract` and `Pillow` are installed by `uv sync`; without the binary,
  scanned pages emit `ocr_unavailable` warnings and other pages still parse)

## Setup

```bash
uv sync
cp .env.example .env   # then fill in API keys as needed
```

Optional extras:

```bash
uv sync --extra ui        # Streamlit dashboard
uv sync --extra postgres  # PostgreSQL driver
uv sync --extra ner       # local biomedical NER (scispacy/spacy)
uv sync --extra analysis  # pandas/numpy/scipy
```

## CLI

```bash
uv run synapse --help
uv run synapse --version
uv run synapse config      # show resolved settings with secrets redacted

# Full pipeline run (retrieval -> extraction -> bridges -> synthesis -> dossier)
uv run synapse run --a "fish oil" --c "raynaud" --before-year 1986

# Budgets, output location, and explicit JSON/Markdown paths
uv run synapse run --a "fish oil" --c "raynaud" --before-year 1986 \
  --max-llm-calls 20 --max-cost-usd 1.0 \
  --output-dir ./data/reports \
  --json-out ./out.json --markdown-out ./out.md

# Resume an interrupted/failed run or force a fresh run for the same config
uv run synapse run --resume <run-id>
uv run synapse run --a "fish oil" --c "raynaud" --before-year 1986 --force

# Seed-paper discovery from A-side and C-side seed papers (PMID or DOI)
uv run synapse run --retrieval-mode seed-papers \
  --seed-a PMID:101 --seed-c "DOI:10.1000/example" \
  --seed-expansion both --before-year 1986

# Hybrid discovery: entity queries plus bounded seed-paper expansion
uv run synapse run --a "fish oil" --c "raynaud" \
  --seed-a PMID:101 --seed-c PMID:201 \
  --seed-expansion references --seed-max-hops 1 --seed-results-per-seed 25

# Recursive bounded citation chasing with explicit depth/breadth/global caps
uv run synapse run --retrieval-mode seed-papers \
  --seed-a PMID:101 --seed-c PMID:201 --seed-expansion both \
  --citation-max-depth 2 --citation-max-frontier 50 --citation-max-nodes 500 \
  --citation-max-edges 5000 --citation-max-paths 1000 --citation-max-lookups 500

# Optional opt-in citation chasing from top entity-query roots
uv run synapse run --a "fish oil" --c "raynaud" \
  --citation-chase-entity-roots --citation-max-depth 2 \
  --citation-max-frontier 10 --citation-max-nodes 100

# Similar Work candidates from co-citation and bibliographic coupling
uv run synapse run --a "fish oil" --c "raynaud" \
  --similar-work --similar-methods both \
  --similar-max-anchors 10 --similar-max-neighbors 50 \
  --similar-max-lookups 100 --similar-max-candidates 100

# Disable or tune Similar Work explicitly (seed/hybrid default to auto-enabled)
uv run synapse run --retrieval-mode seed-papers \
  --seed-a PMID:101 --seed-c PMID:201 --no-similar-work

# Optional span-verified claim extraction from abstracts (disabled by default)
uv run synapse run --a "fish oil" --c "raynaud" --claim-extraction \
  --max-claims-per-document 20 --claim-max-batches-per-document 4

# Bound universal-graph bridge path search in Stage 3
uv run synapse run --a "fish oil" --c "raynaud" \
  --bridge-path-max-hops 3 --bridge-path-max-paths 50 \
  --bridge-path-max-paths-per-source 5

# Load a domain profile file and/or apply nested JSON overrides
uv run synapse run --a "fish oil" --c "raynaud" \
  --domain-profile-file ./profiles/custom.json \
  --domain-profile-override '{"scoring":{"thresholds":{"novel_threshold":85}}}'

# Run the Swanson benchmark evaluation (golden cases + negative control)
uv run synapse eval --output-dir ./data/evaluation --k 5
uv run synapse eval --case fish_oil_raynaud_1986 --max-cost-usd 1.0

# Optional offline pattern-detector benchmark (contradictions/gaps/transfers)
uv run synapse eval --patterns --output-dir ./data/evaluation

# Local corpus mode: upload/parse PDF, DOCX, Markdown, text (no PubMed)
uv run synapse corpus add paper.pdf engineering-notes.md
uv run synapse corpus add scan.pdf --no-process   # enqueue only
uv run synapse corpus process                     # drain ingestion queue
uv run synapse corpus list --jobs                 # documents + queue provenance

# PubMed-free discovery over uploaded documents (engineering profile by default)
uv run synapse corpus run "How can coolant flow prevent thermal runaway?" \
  --document-id 1 --document-id 2 \
  --json-out ./local-report.json --markdown-out ./local-report.md

# Library collections, saved papers, tags, notes, and run links
uv run synapse collections create "Battery Safety" --kind project
uv run synapse collections list
uv run synapse collections save-paper 1
uv run synapse collections add-paper <collection-id> 1
uv run synapse collections tag-paper <saved-paper-id> "thermal"
uv run synapse collections note --collection-id <collection-id> --body "Follow up."
uv run synapse collections link-run <collection-id> <run-id>
uv run synapse collections link-run <collection-id> <local-run-id> --local
uv run synapse collections show <collection-id>
uv run synapse collections archive <collection-id>
# Hard delete requires a state-bound dry-run token (no mutation on dry-run)
uv run synapse collections delete <collection-id> --hard --dry-run
uv run synapse collections delete <collection-id> --hard --confirm-token <token>

# Safe workspace/library/run export, validated transactional import (no secrets)
uv run synapse export workspace --output ./workspace.zip
uv run synapse export library --output ./library.zip --include-run-metadata
uv run synapse export run <run-id> --output ./run.zip --kind pipeline
uv run synapse export run <local-run-id> --output ./local-run.zip --local
uv run synapse import ./workspace.zip --dry-run
uv run synapse import ./workspace.zip --extract-artifacts ./data/restored-artifacts

# Audited hard-delete dry-run/execute for any supported target kind
uv run synapse delete collection <collection-id> --dry-run
uv run synapse delete collection <collection-id> --confirm-token <token>

# SQLite online backup, integrity verification, and migration-aware atomic restore
uv run synapse backup create --output ./data/backups/synapse.db
uv run synapse backup verify ./data/backups/synapse.db
uv run synapse backup restore ./data/backups/synapse.db --target ./data/restored.db

# Local MCP stdio server and optional local HTTP agent API (bearer token required)
export SYNAPSE_AGENT_API__AUTH_TOKEN=replace-with-a-long-local-token
# Optional scopes default to ["read"]; use a JSON list to enable write/run
uv run synapse mcp tools
uv run synapse mcp tools --json
uv run synapse mcp serve
uv run synapse api schema --output ./data/openapi.json
uv run synapse api serve --host 127.0.0.1 --port 8765

# Opt-in corpus scope from library collections/projects (default full corpus unchanged)
uv run synapse run --a "fish oil" --c "raynaud" --collection-id <collection-id>
uv run synapse run --a "fish oil" --c "raynaud" --project-id <project-collection-id>
uv run synapse corpus run "How does coolant flow work?" --collection-id <collection-id>

# Longitudinal project claim ledger with status reviews and evidence links
uv run synapse claims create <collection-id> --subject "Coolant Flow" \
  --predicate prevents --object "Thermal Runaway"
uv run synapse claims list <collection-id> --status proposed --json
uv run synapse claims show <claim-id> --json
uv run synapse claims link-evidence <claim-id> --document-claim-id 1 --stance supporting
uv run synapse claims note <claim-id> --body "Needs replication."
uv run synapse claims status <claim-id> --to supported --reason "Manual review"
uv run synapse claims history <claim-id> --json
uv run synapse claims sync <collection-id>
uv run synapse claims reconcile <collection-id>

# Deterministic new-evidence baselines, delta alerts, and review lifecycle
uv run synapse alerts baseline create <collection-id> --label "Initial corpus"
uv run synapse alerts baseline create-query --query "Coolant flow?" --local-run-id <local-run-id>
uv run synapse alerts baseline list --collection-id <collection-id> --json
uv run synapse alerts compare <baseline-id> --json
uv run synapse alerts compare <baseline-id> --refresh
uv run synapse alerts list <collection-id> --status open --kind new_supporting_evidence
uv run synapse alerts show <alert-id> --json
uv run synapse alerts ack <alert-id> --note "Reviewed"
uv run synapse alerts dismiss <alert-id> --reason "Duplicate evidence"
uv run synapse audit diff --baseline-id <baseline-id> --json

# Library connectors: BibTeX/RIS/Zotero files and PDF/document folders
uv run synapse library import ./library.bib --format auto --collection-name "Imported" --json
uv run synapse library import ./library.ris --dry-run --on-conflict skip --json
uv run synapse library import ./zotero.zotero.json --format zotero --json
uv run synapse library import ./pdfs --format pdf-folder --collection-name "PDF Docs" --json
uv run synapse library export <collection-id> --format bibtex --output ./library.bib --sidecar --json
uv run synapse library export <collection-id> --format ris --output ./library.ris --json
uv run synapse library imports --json
uv run synapse library show-import <job-id> --json

# Grounded study design/quality metadata (deterministic fallback by default)
uv run synapse study-metadata extract <paper-id> --domain-profile biomedical --json
uv run synapse study-metadata show <paper-id> --json
uv run synapse study-metadata list --state conflict --field sample_size --json
uv run synapse corpus extract-metadata <document-id> --domain-profile engineering --json
uv run synapse study-metadata extract <paper-id> --use-llm --json

# Evidence calibration, conflict severity, and falsification signals (offline)
uv run synapse calibration quality <paper-id> --json
uv run synapse calibration conflicts <local-run-id> --local --json
uv run synapse calibration falsification <hypothesis-or-run-id> [--local] --json
uv run synapse calibration show <paper-id> --json

# Profile-driven ontology normalization, alias resolution, validation, and mapping
uv run synapse ontology map "DHA" --profile biomedical --json
uv run synapse ontology list --profile biomedical --ontology chebi --json
uv run synapse ontology validate tests/fixtures/ontology/biomedical_mapping.json --json
uv run synapse ontology map-paper <paper-id> --profile biomedical --json
uv run synapse ontology map-run <local-run-id> --local --profile engineering --json
uv run synapse ontology mappings --paper-id <paper-id> --status ambiguous --json

# Canonical audit bundle export and offline verification (no LLM/network calls)
uv run synapse audit export <run-id>
uv run synapse audit verify <run-id>
uv run synapse audit export <local-run-id> --local
uv run synapse audit verify <local-run-id> --local
uv run synapse audit verify-bundle data/reports/<run-id>/audit_bundle.json \
  --artifact-root data/reports/<run-id> --expected-bundle-hash <sha256>

# Deterministic run/report diff and reproducibility checks (no LLM/network)
uv run synapse diff <left-run-id> <right-run-id>
uv run synapse diff <left-local-run-id> <right-local-run-id> --local
uv run synapse diff <left> <right> --max-entries 100 --max-value-chars 300

# Opt-in machine-readable JSON contracts on stdout (single versioned envelope)
uv run synapse run --a "fish oil" --c "raynaud" --before-year 1986 --json
uv run synapse diff <left-run-id> <right-run-id> --json
uv run synapse audit verify <run-id> --json
uv run synapse eval --patterns --output-dir ./data/evaluation --json
uv run synapse corpus list --json
uv run synapse corpus run "How can coolant flow prevent thermal runaway?" --json
uv run synapse collections show <collection-id> --json
uv run synapse export workspace --output ./workspace.zip --json
uv run synapse import ./workspace.zip --dry-run --json
uv run synapse delete collection <collection-id> --dry-run --json
uv run synapse backup create --output ./data/backups/synapse.db --json
uv run synapse backup verify ./data/backups/synapse.db --json
```

Human output remains the default and is unchanged. Machine-readable
commands emit a single `cli-json-v1` envelope (`command`, `ok`, versioned
`data`, or stable `error.code`) on stdout with no mixed human text; see
[docs/contracts.md](docs/contracts.md) for schemas, error codes, and
version/deprecation rules.

`synapse run` stores per-stage pipeline state in `runs.manifest["pipeline"]`.
Re-running the same scientific config reuses a completed run and rewrites the
same dossier without calling external APIs or the LLM; a failed or interrupted
run resumes from the first incomplete stage (budget caps can be raised on
resume without changing the config fingerprint). Use `--verbose` for debug
Rich logging.

Every completed pipeline run and local discovery run writes
`audit_bundle.json` beside its JSON/Markdown artifacts and persists the bundle
path, hash, and schema version on the run row. Completed runs without a bundle
can be exported later with `synapse audit export`; `synapse audit verify`
checks the bundle against both artifacts and database metadata and exits `1`
with specific error codes on tamper or missing files. `verify-bundle` verifies
a standalone bundle without database access.

`synapse diff` compares two completed pipeline runs or two local discovery runs
with deterministic config, evidence, and model-output sections and reports
whether differences are expected from config/evidence changes, pure model-output
variance, or unexpected deterministic drift.

## Safe Export, Backup, and Deletion Audit

- `synapse export workspace|library|run` writes deterministic `0600`
  `synapse-export-v1` zip archives (`manifest.json`, `data/records.json`,
  optional checksummed artifacts). Exports redact secret-like keys, remove
  machine paths, exclude raw `llm_calls` messages/responses always, and exclude
  `http_cache` unless `--include-raw-cache` is explicit (query/header/body
  secrets are still redacted and the manifest records the policy).
- `synapse import` fully validates schema version, checksums, sizes, record
  columns/types, and FK closure before writes; imports run transactionally and
  preserve IDs, timestamps, positions, notes, tags, and run links. Conflicts
  fail with zero partial writes; `--dry-run` validates without mutation.
- Hard deletions use a state-bound dry-run manifest (`deletion-dry-run-v1`) with
  exact affected/retained row counts/IDs and a confirmation token. Execution
  recomputes state, rejects stale or invalid tokens, cascades in one
  transaction, and verifies SQLite FK/orphan cleanliness. Run artifacts are
  retained unless `--delete-artifacts` is explicit.
- `synapse backup create` uses SQLite's online backup API, writes a `0600`
  snapshot plus `backup-manifest-v1` SHA-256/size/revision/count metadata.
  `verify` checks manifest, checksum, SQLite `integrity_check`,
  `foreign_key_check`, and schema revision. `restore` validates to a temporary
  file, migrates older revisions to head (rejecting newer-than-head), verifies
  counts/integrity/FKs, and atomically replaces only with explicit `--replace`.
  Backups are full local snapshots and may contain sensitive cache/LLM metadata;
  no environment API keys are stored in the DB.
- The dashboard Library danger zone shows a dry-run affected/retained preview
  and requires a matching token/confirmation before permanent deletion.

## Local Agent API (MCP + optional HTTP)

`synapse mcp serve` exposes a bounded MCP stdio JSON-RPC server and
`synapse api serve` exposes an optional loopback-local HTTP API; both wrap the
same strict tool registry over existing services. Configure a local bearer
token with `SYNAPSE_AGENT_API__AUTH_TOKEN` (stored as `SecretStr`, redacted by
`synapse config`) and explicit scopes with
`SYNAPSE_AGENT_API__SCOPES='["read","write","run"]'` (default is `read` only).

- Read tools cover stored paper/local-document search, claims and evidence
  spans, runs/dossiers, evidence trails, patterns, bridge paths, communities,
  diffs, run audit verification, validation plans, and library views.
- Write tools create/update collections, save/add papers, create/tag
  collections/papers, create/update notes, and link/unlink runs; destructive
  delete/import/backup/export tools are intentionally not exposed.
- Run tools (`run_pipeline`, `run_local_discovery`) require the `run` scope and
  explicit `max_llm_calls` and `max_cost_usd` budgets; read tools never invoke
  LLMs or network providers.
- Every list tool has strict input validation (`extra=forbid`), bounded
  `limit` (max 100), and opaque filter-bound cursors; the registry enforces a
  global `max_response_bytes` cap with explicit truncation warnings.
- HTTP requires `Authorization: Bearer <token>`, defaults to `127.0.0.1:8765`,
  refuses non-loopback binds unless `--allow-remote`/config opt-in is set, has
  no permissive CORS, and exposes `GET /healthz`, `GET /openapi.json`,
  `GET /v1/tools`, and `POST /v1/tools/<tool_name>`. OpenAPI 3.1 paths and MCP
  `tools/list` schemas come from the same Pydantic tool models.
- Per-token token-bucket rate limiting returns `rate_limit_exceeded` (HTTP
  `429` + `Retry-After`). Invocation metadata is audited in
  `agent_audit_events` (migration `0015`) with token fingerprints and argument
  hashes only; raw tokens/arguments/results/secrets are never stored.
- Tests use local fake providers and in-memory/local-loopback transports only;
  no tests hit real URLs.

## Collection-Scoped Discovery Runs

Library collections and projects can optionally act as an explicit corpus
scope for new pipeline or local-corpus runs. Existing runs without a scope keep
their exact default fingerprints, manifests, and behavior.

- `--collection-id <id>` accepts any active collection/project/reading list;
  `--project-id <id>` additionally requires `kind=project`; both flags are
  mutually exclusive. Missing or archived collections fail clearly.
- The scope resolver snapshots membership and paper content hashes at run
  start. Pipeline `RunConfig` fingerprints include the scope only when opted
  in, and pipeline `corpus_hash` plus manifest/dossier/audit provenance include
  the collection id, member snapshot, membership hash, and filtered counts.
- Biomedical pipeline scope filters query hits, seeds, citation/similar-work
  expansion, and direct candidates to saved papers with usable PMIDs before
  fetching. Uploaded manual documents and non-PMID papers are excluded with
  explicit warnings; an empty scoped corpus fails instead of falling back to
  full PubMed.
- Local corpus scope restricts extraction/discovery to completed uploaded
  documents saved in the collection. Non-local saved papers are ignored with a
  warning; explicit `--document-id` values outside the collection fail closed.
  Scope provenance/fingerprint is stored on `local_runs` (migration `0016`),
  report JSON/Markdown, and local audit config; reports without the optional
  `collection_scope` field remain valid.
- Scoped pipeline and local runs are automatically and idempotently linked to
  the collection (`collection_runs` / `collection_local_runs`), so they appear
  under the collection's linked runs and in the dashboard run provenance.
- Dashboard Run New and Corpus tabs expose opt-in collection scope selectors
  with clear member/exclusion indicators; default selection is full corpus.

## Longitudinal Claim Ledger and Review Statuses

Each project/collection can maintain a persistent claim ledger linked to
extracted document claims, evidence spans, saved papers, runs, hypotheses,
local-run patterns, notes, and reviewer history:

- Canonical claim identity reuses `compute_claim_key` over normalized
  subject/predicate/object, polarity, and sorted qualifiers; duplicates within a
  collection fail with a stable conflict while the same claim can exist in
  different collections.
- Statuses are `proposed`, `supported`, `contested`, `validated`, `rejected`,
  and `stale`, governed by an explicit transition matrix. Every transition
  requires a non-empty reason; `validated` requires supporting evidence and no
  opposing evidence.
- Status transitions append tamper-evident review events with sequence
  numbers, evidence-count snapshots, previous/event SHA-256 hash chaining, and
  `claims history --verify` verification.
- Evidence links carry `supporting` / `opposing` / `context` stance and can
  target saved papers, papers, pipeline/local runs, hypotheses, and local-run
  patterns (validated against collection membership/run linkage). Notes can
  target ledger claims through existing note APIs (`--claim-id`).
- Collection archive is read-only for ledger mutations; deleting a paper/run
  cascades its links/evidence while keeping the claim for review, and
  `claims reconcile` marks evidence-dependent claims `stale` with audited
  events. Deleting a collection cascades its entire ledger.
- `claims sync` imports canonical claims/evidence from collection documents or
  linked runs/patterns idempotently. Migration `0017` adds the ledger tables
  and claim-targeted note support; workspace/library export, deletion dry-run
  impacts, and backups include the new tables.

## New-Evidence Alerts and Delta Updates

Collections/projects and query/run scopes can store immutable deterministic
baselines and classify new material into reviewable alerts without any LLM or
network calls:

- `alert-baseline-v1` snapshots aggregate documents (paper/content/ingestion
  hashes, metadata, retraction markers), canonical extracted claims and exact
  quote-hash evidence, claim-ledger state, deterministic local-run patterns, and
  content-derived run/config provenance. Timestamps, run IDs, cache/resume
  flags, local paths, and input ordering are excluded from the snapshot hash;
  repeated capture of unchanged state returns the same baseline.
- Comparing a baseline against current collection state or a new run emits
  deterministic, sorted alerts for `new_supporting_evidence`,
  `new_opposing_evidence`, `new_contradiction`, `gap_filled`,
  `new_transfer_candidate`, `source_document_changed`, and
  `source_document_retracted`. Every alert records exact document/chunk/quote
  provenance, quote SHA-256, baseline/new snapshot hashes, scope key, config
  compatibility checks, and deterministic content-based `alert_key`.
- Repeated compare returns the existing comparison and zero new alert rows;
  unchanged corpora produce `no_material_changes`. Config/profile/pattern
  incompatibility fails with `alert_config_incompatible` instead of
  misclassifying semantic changes; `--refresh` stores a new baseline without
  mutating historical snapshots.
- Alerts support `open` / `acknowledged` / `dismissed` review states with
  reviewer notes and reasons; archived collections are read-only for baseline
  capture/compare/review while historical feeds remain readable. Alerts never
  auto-mutate claim-ledger statuses.
- Migration `0018` adds `alert_baselines`, `alert_comparisons`, and
  `alert_records`. Collection deletion cascades them with exact dry-run
  counts; deleting papers/runs retains historical alert records. Workspace and
  library export/import preserve the tables. CLI `synapse alerts ...` and
  `synapse audit diff --baseline-id` plus the dashboard **Alerts** tab expose
  baseline capture, compare/no-op summaries, provenance, feed filters, and
  acknowledge/dismiss controls.

## Library Import/Export Connectors

`synapse library ...` lowers the friction of bringing an existing researcher
library into Synapse and exporting it back out without network or automatic LLM
calls:

- **Formats:** deterministic pure-Python BibTeX, RIS, and Zotero-compatible JSON
  parsers/writers with encoding fallback, nested-brace/continuation handling,
  creator/tag/journal/volume/issue/pages extraction, and malformed/partial entry
  warnings instead of aborting the whole file.
- **Dedupe and conflicts:** import resolves existing papers by normalized
  DOI, PMID, `content_hash` (title + abstract), then deterministic imported
  source key. Compatible duplicates reuse the existing paper and add idempotent
  collection membership/tags/notes; conflicting identifiers or titles are
  reported as `conflict` entries (default `--on-conflict skip`, optional
  `link-existing`/`update`) rather than silently overwriting metadata.
- **Idempotency and provenance:** repeated imports create no duplicate papers,
  saved papers, memberships, tags, or notes. Every import persists a
  `library-import-v1` job plus per-entry `library_import_entries` with raw-entry
  hashes, parsed fields, matched identifiers, warnings, and outcome counts.
  Original bibliographic fields are stored in `paper_bibliographic_metadata` for
  lossless export roundtrip.
- **Collection roundtrip:** BibTeX/RIS exports write a deterministic
  `library-connector-v1` sidecar (`<stem>.synapse.json`) preserving collection
  membership/order, collection tags, saved-paper tags, and collection/paper
  notes; Zotero JSON carries collections/tags/notes natively. Re-import restores
  them idempotently.
- **PDF/document folders:** `--format pdf-folder` walks folders deterministically
  (optional recursion), skips hidden/temp/unsupported files with warnings, and
  maps files through the existing local upload parser (no knowledge extraction
  or LLM by default). Identical bytes dedupe by content SHA-256; parsed DOI/PMID
  matches merge document structure into an existing bibliographic paper when
  safe, or report conflicts if the target already has content.
- Migration `0019` adds the connector provenance tables; workspace/library
  export/import includes them, and collection deletion clears/deletes
  collection membership while retaining global import job audit history.

## Study Design and Quality Metadata

P2.1 adds optional, span-grounded study design/quality metadata without changing
existing runs or reports when metadata is absent:

- Migration `0020` adds `study_metadata_records`, `study_metadata_fields`, and
  `study_metadata_evidence` with cache/idempotency keys over paper content,
  profile/version, prompt/schema version, and extraction mode.
- Extracted fields cover `study_type`, `model_population`,
  `intervention_exposure`, `sample_size`, `endpoints`, `limitations`, and
  `publication_type`. Values are deterministic-normalized (categorical
  snake_case, sample-size integer/range parsing, sorted endpoint/limitation
  lists) and validated against profile allowed vocabularies.
- Every grounded field must resolve to an exact or normalized quote span in a
  referenced chunk (or abstract fallback chunk). Ungrounded/unknown-field/invalid
  value candidates are rejected with warning codes such as
  `ungrounded_study_field`, `invalid_study_type`, and `invalid_sample_size`.
- Aggregation is deterministic and conservative: absent fields are explicit
  `not_reported`, incompatible values across chunks become `conflict` with
  sorted candidates and all evidence, and compatible evidence merges spans.
- `study-metadata extract` and `corpus extract-metadata` default to offline
  deterministic profile-pattern fallback; `--use-llm` is explicit opt-in with
  bounded batches and untrusted-text/strict-schema prompt instructions. Empty
  LLM results fall back to grounded patterns with an explicit warning.
- Original publication/item metadata can supply an explicit
  `publication_type` fallback (`metadata_fallback`) without fabricating quotes.
- Evidence trail document views optionally include a compact study-metadata
  summary; workspace/library export/import includes the new tables; the
  dashboard Corpus document panel shows fields/states/quotes and supports
  fallback extraction.
- Confidence scoring adds an optional profile-configurable `study_quality`
  component with explicit inputs/penalties; it is disabled by default so
  existing scores/rubrics remain unchanged unless enabled in a profile.

## Evidence Calibration and Conflict Severity

P2.2 adds profile-declarative, deterministic evidence reliability weighting,
conflict severity, and falsification summaries:

- `EvidenceCalibrationSpec`, `ConflictSeveritySpec`, and `FalsificationSpec` on
  `ScoringProfile` declare all input weights/penalties/thresholds; defaults keep
  existing confidence scores unchanged until enabled/overridden.
- Per-paper evidence quality combines P2.1 study metadata states/types, source
  type and publication-type weights, explicit reference-year recency half-life,
  retraction/erratum status normalized from ingestion/library metadata, and
  available citation-graph/document-reference context. Missing/unknown inputs
  are explicitly listed and penalized, and every component exposes its inputs,
  weight, contribution, and explanation.
- Contradiction conflicts are calibrated into `none`/`low`/`moderate`/`high`/
  `critical` severity with profile-weighted side quality, balance, breadth,
  metadata-conflict bonus, retraction/unknown penalties, deterministic support/
  oppose scores, strongest-evidence references, and disagreement summaries.
- Optional `evidence_calibration` confidence component uses calibrated quality
  assessments with explicit component inputs; profile overrides change scores
  and fingerprints deterministically.
- Deterministic falsification summaries produce ordered, bounded "what would
  change this conclusion" signals from confidence-drop thresholds, conflict
  severity, retracted/missing/low-quality sources, unknown study fields, and
  linked validation-plan falsification criteria — no LLM calls.
- Migration `0021` adds `evidence_quality_assessments`,
  `conflict_severity_assessments`, and `falsification_summaries` with input-hash
  idempotency. Workspace/library export imports the tables. CLI
  `synapse calibration quality|conflicts|falsification|show` and the dashboard
  Evidence Trail/Corpus calibration panels expose breakdowns and provenance.

## Ontology Normalization and Mapping

P2.3 adds profile-configurable ontology normalization, alias resolution,
ambiguity handling, and persistent mapping provenance without network calls or
automatic LLM spending:

- `OntologyMappingSpec` on domain profiles declares enabled ontologies
  (MeSH/ChEBI/HPO/UMLS/custom), terms, aliases with source/confidence/status,
  manual overrides, minimum confidence, ambiguity margin/policy, replacement
  following, and archived-term handling. Built-in biomedical and engineering
  profiles include small offline catalogs; defaults keep existing graph/claim/
  pattern keys unchanged.
- Deterministic normalization (NFKC, casefold, punctuation/whitespace) resolves
  exact canonical IDs, preferred labels, synonyms, normalized forms, and manual
  overrides. Equal/near-equal candidates become `ambiguous` with sorted
  candidates and `canonical_id=null` by default; `highest_confidence` is an
  explicit deterministic alternative. Manual overrides win with reason/source
  provenance and record conflicting auto candidates.
- Deprecated terms report replacement provenance and optionally follow active
  replacements; archived terms only map with explicit opt-in; removed terms
  never map. Validation rejects invalid prefixes, duplicate IDs/aliases,
  missing replacement targets/cycles, and unknown/conflicting overrides with
  stable errors.
- Migration `0022` adds `ontology_terms`, `ontology_aliases`, and
  `ontology_mappings`. Mapping records persist surface forms separately from
  canonical IDs, candidates, confidence, profile/input hashes, and target
  provenance for concepts, claim subjects/objects, entities/aliases, MeSH terms,
  and local-run pattern concepts; source spans and existing claim/pattern keys
  are never mutated. Workspace/library export imports the tables and paper
  deletion cascades paper mappings.
- CLI `synapse ontology map|list|validate|map-paper|map-run|mappings` exposes
  versioned `--json` contracts and stable errors; the dashboard Corpus document
  panel shows mapped/ambiguous statuses, canonical IDs, confidence, and
  candidates.

## Dashboard

The Streamlit dashboard is a thin UI over `synapse.services`; it reads stored
runs and validated dossiers directly from the database and renders no domain
logic in the UI.

```bash
uv sync --extra ui        # install the Streamlit extra (also in the dev group)
uv run streamlit run app/dashboard.py
```

The dashboard runs headless via `.streamlit/config.toml`: it does not launch or
close a browser. Open the URL printed in the terminal (usually
`http://localhost:8501`) manually in whichever browser you prefer, and stop the
server with Ctrl+C in the shell.

- Viewing existing dossiers requires no API keys or network access. Runs that
  are incomplete, cancelled, or failed show their status, error, and per-stage
  state.
- The **Run New** tab accepts a retrieval mode: entity pair, seed papers, or
  hybrid; optional publication-year cutoff and seed expansion settings; and
  advanced retrieval/LLM budget limits plus citation-chase depth, per-hop
  breadth, global node/edge/path caps, opt-in entity-root chasing, and optional
  span-verified biomedical claim extraction controls (disabled by default, with
  max claims and max claim batches per document). Seed text
  areas accept one PMID or DOI per line. Submitting a configuration that
  already completed reuses the cached run without external calls; a fresh run
  requires the configured source and LLM providers.
- Runs execute in a background job while the UI updates. The active-run panel
  shows a live six-stage stepper, progress bar, elapsed time, LLM call/cost
  usage, stage summaries/details, retrieval warnings, and a timestamped progress
  log. **Stop pipeline** requests cooperative cancellation, stops at the next
  safe pipeline boundary, marks the run `cancelled`, and preserves completed
  stages so running the same query again resumes from the first incomplete
  stage.
- The **Evidence Trail** tab shows bounded claim/step/bridge/bridge-path
  drill-downs with quote grounding statuses, document titles/locations, and
  graph/community context. The **Corpus** tab includes the matching local
  evidence trail for hypotheses, structured plan items, detected patterns
  (including support/oppose roles and polarity), bridge candidates, bridge
  paths, and extracted claims.
- The **Compare** tab compares two pipeline runs or two local runs, showing the
  reproducibility status/digests and separate Config, Evidence, Model output,
  and informational artifact-checksum change tables.
- **Dossier**, **Citation Map**, **Bridges**, and **Provenance** tabs show the
  hypothesis, scores, causal chain, experimental protocol, bridge network,
  citations, verification reports, models/prompt/rubric versions, seed
  resolution/expansion provenance, persisted citation-graph edge/path summaries
  and bounded discovery-path rows, Similar Work candidate evidence, scoring and
  validation provenance (validation template, scoring-profile hash, novelty
  thresholds), universal-graph/bridge-path summaries, and JSON/Markdown dossier
  downloads. The **Citation Map** tab renders an
  interactive timeline of stored citation edges, authors, and ranked bridges:
  publication year is the x-axis, node size reflects in-run citation counts,
  colors represent deterministic citation/bridge/author clusters, and optional
  author/bridge overlays expose stored metadata. Citation counts keep in-run
  edge counts separate from reported Europe PMC `citedByCount` values captured
  in citation record metadata, and the map warns clearly when a run has no
  stored citation edges yet.
- The **Corpus** tab uploads PDF/DOCX/Markdown/text files, processes the
  ingestion queue, lists documents with section/chunk/reference/concept/claim
  counts, inspects chunks/references/concepts/claims, runs local discovery with
  optional document restriction and advanced domain-profile file/override
  inputs, and displays/downloads the grounded report JSON and Markdown
  including local report provenance, communities, bridge paths, detected
  contradictions/gaps/cross-domain transfers, and structured validation plans.
- The **Library** tab creates/archives collections, projects, and reading
  lists; adds/removes saved papers; attaches tags and notes; links pipeline and
  local runs; and lists the global saved-paper library. Run views also expose
  contextual "Add to collection" controls.

## Local Corpus Mode

`synapse corpus` and the dashboard **Corpus** tab provide literature discovery
over local uploaded documents without PubMed or other external literature APIs.
The first supported technical domain is **engineering/scientific documents**
via the `engineering` domain profile (`--domain-profile engineering` is the
local default).

- **Upload & queue** (`core/ingestion.py`, `services/local_corpus.py`): supports
  PDF, DOCX, Markdown (`.md`/`.markdown`), and plain text. Uploads are validated
  for media type and byte size, content-hash deduplicated against completed
  jobs, stored under `SYNAPSE_INGESTION__UPLOAD_DIR`, and queued in
  `ingestion_jobs` for immediate or deferred processing.
- **Parsing & provenance**: PDFs are parsed page-by-page with `pymupdf` and
  fall back to `pytesseract` OCR for pages below `ocr_min_chars` (recording
  `ocr_used`/`ocr_unavailable` warnings); DOCX uses `python-docx` including
  headings and tables; Markdown is split by headings; text is plain UTF-8.
  Parsed documents are persisted as `papers` rows (`source=manual`,
  `source_id=<job id>`) with offset-preserving `document_sections` and
  `document_chunks` (including page provenance), extracted metadata, and
  DOI/PMID/year/title references in `document_references`. Chunk size/overlap
  and per-document chunk caps are configurable; truncation is recorded as a
  warning.
- **Grounded knowledge extraction** (`core/local_corpus.py`): chunks are
  batched within configured char/chunk/batch caps and sent through the bounded
  `LLMClient` structured-output interface against the active domain profile's
  concept types and claim predicates. Every concept/claim quote is verified
  against its exact chunk using `core/evidence.py`: exact matches are preferred,
  with a whitespace/case/Unicode-normalized fallback that maps back to original
  character offsets. Verified claim evidence spans (chunk/document offsets,
  quote hash, verification method, section/page provenance) persist in
  `claim_evidence`; claims also carry a deterministic `claim_key`, polarity,
  qualifiers, and canonical subject/object fields. Invalid types, predicates,
  and ungrounded items are dropped with warnings, and per-document claim counts
  are capped by `MAX_CLAIMS_PER_DOCUMENT`. Aggregated concepts/claims persist in
  `document_concepts`/`document_claims`; successful extractions are cached per
  content hash/profile/prompt/schema version with rejected-item warning counts
  recorded in the extraction marker.
- **Local discovery**: builds a document-concept-claim NetworkX graph wrapped
  in the shared `UniversalGraph` abstraction, detects deterministic greedy-
  modularity communities (with connected-component fallback), ranks
  query-relevant concepts and cross-document bridge candidates using
  betweenness centrality, claim support, document spread, and lexical
  relevance, retrieves top evidence chunks with deterministic BM25 plus optional
  cached vector similarity (`core/embeddings.py`), and adds semantic document
  similarity edges to the graph when embedding chunks/documents are available.
  Hybrid retrieval fuses normalized BM25 and cosine scores (`lexical_score`,
  `semantic_score`, `embedding_model` on evidence chunks); semantic edges are
  reported under `semantic_edges` and `graph.semantic_edge_count`. Bounded
  path search (`core/bridge_paths.py`) connects query-relevant and bridge
  concept nodes with evidence-scored direct/multi-hop paths, recording
  community crossing, hops, support provenance, and truncation reasons under
  `bridge_paths` (plus `communities` and `graph.community_count`). Pattern
  detectors (`core/patterns.py`) use domain-profile relation polarity semantics
  to surface evidence-backed contradictions (opposing positive/negative claims
  for the same concept pair), gaps (co-occurring concepts without a direct
  claim), and cross-domain transfers (two-claim chains crossing documents or
  communities through a bridge concept). Records include deterministic IDs,
  scores, document/claim provenance, and grounded quotes under `patterns`
  (bounded by `MAX_PATTERNS`, version `pattern-v1`). If no embedding model is
  configured, or the provider fails, retrieval falls back to BM25 and the run
  records explicit `semantic_retrieval:*`/`semantic_graph:*` warnings instead of
  failing. The LLM is asked for a typed `LocalDiscoveryDraft`; mechanism chains
  and evidence quotes are verified against the exact local chunks, and optional
  structured validation plans are verified generically against the active
  profile's validation template sections, linked mechanism steps, and grounded
  document/chunk quotes. Reports persist to `local_runs` and to
  `SYNAPSE_REPORT_DIR/local/<run_id>/report.json` + `report.md` with profile
  version, validation template, and scoring-profile provenance; Markdown /
  dashboard views render communities, bridge paths, detected patterns, and
  structured validation plans; failures are recorded on the run and surfaced
  with the error.

Engineering concepts cover systems, components, materials, processes, methods,
metrics, parameters, constraints, failure modes, tools, and other; claims use
the engineering relation vocabulary and chain roles (`cause`, `mechanism`,
`effect`). Local corpus LLM calls are logged in `llm_calls` with `run_id=NULL`
because they are separate from biomedical pipeline runs.

## Library, Collections & Notes

Synapse remains a single-local-workspace application (no user/auth model yet).
Library data is organized with additive tables and does not change retrieval,
discovery corpora, config hashes, or cached runs unless a user explicitly
organizes items:

- **Collections** (`collections`) are typed containers with `kind` =
  `project`, `collection`, or `reading_list`. They start flat (no enforced
  hierarchy), with `archived_at` for non-destructive archiving and hard delete
  available only as an explicit action.
- **Saved papers** (`saved_papers`) reference any canonical `papers.id` row,
  including PubMed papers and uploaded local documents; one saved record exists
  per paper. Collection membership is stored in `collection_papers` with a
  `position` field for reading-list ordering.
- **Tags** (`tags`) have case/whitespace-normalized unique names and explicit
  join tables (`saved_paper_tags`, `collection_tags`).
- **Notes** (`notes`) attach to exactly one target: a collection, saved paper,
  pipeline run, or local run, enforced with nullable foreign keys plus a CHECK
  constraint.
- **Run links** use explicit foreign-key tables (`collection_runs`,
  `collection_local_runs`) for pipeline and local runs; links are idempotent
  and preserve cached run state/config fingerprints.
- **Archive/delete semantics**: collections archive by default and can be
  restored; `--hard`/`hard=True` permanently deletes. Removing a paper from a
  collection keeps it globally saved. Unsaving removes its memberships, tags,
  and paper notes. Deleting collections/runs/papers cascades link rows.

## Universal Graph & Discovery

Shared graph and discovery modules are reused across Stage 3 biomedical runs
and local-corpus discovery:

- **Universal graph + communities** (`core/universal_graph.py`,
  `core/communities.py`): deterministic node/edge attribute merging, graph
  summaries, greedy-modularity community detection, and connected-component
  fallback. Citation-map clustering reuses the same community helper.
- **Bounded bridge paths** (`core/bridge_paths.py`): deterministic simple-path
  search with hop/frontier/node/edge/path caps, symmetric deduplication,
  evidence/community/specificity/brevity scoring, and run-scoped persistence in
  `bridge_paths`. Stage 3 builds a universal graph from run-corpus co-mentions
  and stored claims, detects communities, persists ranked A/C anchor paths, and
  records graph/community/anchor/truncation provenance under
  `runs.manifest["bridge_scoring"]["bridge_paths"]`.
- **Pattern detectors** (`core/patterns.py`): relation-polarity-aware
  contradiction detection, unclaimed co-occurrence gaps, and cross-domain
  transfer chains with deterministic IDs, scores, metadata, and grounded
  evidence quotes. Local reports expose `patterns` and `pattern_version`.
- **Structured validation plans** (`core/validation.py`): generic template-driven
  plan verification for local hypotheses and profile validation sections, with
  linked-step, PMID, and grounded document/chunk evidence checks.
- **Local report fields**: `communities`, `bridge_paths`, `patterns`,
  `semantic_edges`, `graph.community_count`, `pattern_version`,
  `validation_plan_version`, and profile/validation/scoring provenance fields
  are persisted in `local_runs.report` and `report.json`/`report.md`.
- **Dashboard exposure**: the **Corpus** tab renders local report provenance,
  graph metrics, communities, bridge paths, patterns, and structured plans; the
  **Provenance** tab renders scoring/validation provenance and universal-graph
  bridge-path summaries for pipeline runs.

## Evaluation & Swanson Benchmark

`core`/`eval` provides golden cases for fish oil → Raynaud's (pre-1986),
magnesium → migraine (pre-1988), and an aspirin → headache direct-evidence
negative control. `synapse eval` runs the full pipeline per case (reusing
cached completed runs when configs match) and writes
`evaluation_report.json` and `evaluation_report.md` containing:

- recovery@k, first-hit rank, and golden-concept recall@k with per-case concept
  coverage diagnostics;
- citation validity and Dossier provenance traceability for every emitted PMID;
- novelty false-positive rate on negative controls and raw disjointness metrics;
- LLM call/token/cost totals plus evaluation-incremental cost;
- metric definitions, case definitions, pipeline/prompt/rubric versions, and a
  reproducibility hash that ignores timestamps and other volatile fields.

Optional offline pattern-detector benchmark cases (`synapse eval --patterns`)
exercise contradictions, gaps, and cross-domain transfers against self-contained
local fixtures. They write `pattern_evaluation_report.json` and
`pattern_evaluation_report.md` with recall, precision, evidence coverage,
per-case matched/missing/unexpected patterns, and a reproducibility hash.

Default `uv run pytest` runs unit/integration tests only. Run the offline
benchmark suite with `uv run pytest -m "eval and not live"`; optional live
benchmark tests are marked `eval` and `live`.

## Canonical Audit Bundles & Verification

`core/audit.py` defines the deterministic `audit-bundle-v1` contract shared by
pipeline runs and local corpus discovery:

- Canonical JSON hashing (`sort_keys`, compact separators, UTF-8, no NaN),
  SHA-256 artifact hashing, and `bundle_hash = sha256(canonical_json(bundle
  without bundle_hash))`.
- Bundle sections: `subject` (kind/id/status/fixed run timestamps),
  `provenance` (package/pipeline/profile versions, concept/claim schemas,
  validation template, scoring-profile hash, model/prompt/rubric versions,
  LLM usage), sanitized `config` (volatile `output_dir`/profile/upload paths
  dropped and secret-like keys redacted), deterministic `inputs` (source
  corpus identifiers/content hashes), `summary`, relative-filename `artifacts`
  with hashes/sizes, and `evidence` (locator/kind/quote-hash refs plus
  count/by-kind/digest).
- `artifacts` are pipeline `dossier.json`/`dossier.md` or local
  `report.json`/`report.md`, stored as stable relative filenames so moving
  artifacts or re-exporting on another machine does not change the hash.
  Existing dossier/local report schemas and default config fingerprints are
  unchanged.
- Verifiers check schema version, bundle hash, completed subject, required
  artifacts and hashes/sizes, evidence digest/quote hashes, summary/provenance
  consistency with the JSON artifact, and optional database consistency
  (config hash, manifest artifact hashes, persisted audit metadata). Error codes
  include `unsupported_schema_version`, `bundle_hash_missing`,
  `bundle_hash_mismatch`, `subject_not_completed`, `artifact_missing`,
  `artifact_size_mismatch`, `artifact_hash_mismatch`,
  `artifact_role_mismatch`, `missing_required_artifact`, `unexpected_artifact`,
  `evidence_digest_mismatch`, `evidence_quote_hash_mismatch`,
  `summary_mismatch`, `provenance_mismatch`, `config_hash_mismatch`,
  `db_manifest_hash_mismatch`, `db_bundle_metadata_mismatch`, and
  `bundle_file_invalid_json`.
- Migration `0014` adds nullable `audit_bundle_path`, `audit_bundle_hash`, and
  `audit_bundle_schema_version` columns to `runs` and `local_runs`; legacy rows
  remain valid and can be exported explicitly. Export, generation, and
  verification never call an LLM or external API.

## Evidence Trail API & Drill-Down

`services/evidence_trail.py` provides strict `evidence-trail-v1` view models
and read-only builders exposed through:

- `DashboardService.get_evidence_trail(run_id, query=EvidenceTrailQuery(...))`
- `LocalCorpusService.get_evidence_trail(run_id, query=EvidenceTrailQuery(...))`

Each trail resolves bounded roots (`chain_step`, `protocol_item`, `hypothesis`,
`structured_plan_item`, `pattern`, `bridge`, `bridge_path`, `claim`) into
evidence records carrying a quote with `quote_sha256`, grounding status and
stored chunk/page/offset location, document metadata, optional claim details,
graph node/edge/community/path context, and explicit issues. Quote grounding
reuses `core.evidence.locate_chunk_evidence_span`/`locate_evidence_span`;
protocol/PMID-only citations remain visible as `missing_quote`, unmatched
quotes as `unverified`, and missing document/chunk/claim references as
`dangling_reference` (surfaced with an issue code, `integrity_ok=False`, and
rejected when `strict_dangling=True`).

Queries are deterministic and bounded by `max_roots`, `max_evidence_per_root`,
`max_total_records`, `max_total_chars`, and `max_quote_chars` with explicit
`truncation_reasons` and full quote hashes even when displayed text is
truncated. No LLM/network calls, schema migrations, or persisted report/dossier
changes are involved. The dashboard **Evidence Trail** tab and the **Corpus**
local-run evidence section render these views using only `synapse.services`.

## Run Diff & Reproducibility Checks

`core/diff.py` defines the deterministic `diff-v1` snapshot and diff contract;
`services/diff.py` loads read-only canonical snapshots from persisted pipeline
runs and local reports. Entry points:

- `DashboardService.diff_runs(left_run_id, right_run_id, query=DiffQuery(...))`
- `LocalCorpusService.diff_runs(left_run_id, right_run_id, query=DiffQuery(...))`
- CLI `synapse diff <left> <right> [--local] [--max-entries N] [--max-value-chars N]`
- Dashboard **Compare** tab

Canonical snapshots separate:

- **Config/profile**: sanitized config, domain/profile/schema versions,
  validation template, scoring profile hash/thresholds, prompt/rubric/model
  provenance, and local query.
- **Evidence**: corpus hashes, pipeline papers or local documents/content
  hashes, extracted claims/evidence spans, citations, and normalized evidence
  locators/quote hashes.
- **Model output**: scores with component breakdowns, bridges, bridge paths,
  communities, patterns, verification status, hypotheses, protocols/structured
  plans, summaries, and warnings.

Diff reports group changes into `config_changes`, `evidence_changes`, and
`model_output_changes` with bounded before/after values, full value SHA-256
hashes when truncated, keyed paths (`bridges[entity].score`,
`patterns[pattern_id].evidence[...]`, etc.), and deterministic ordering/bounds.
Raw artifact checksum changes are shown separately as informational because
dossier/report files contain run IDs and generated timestamps.

Reproducibility assessment uses stored config fingerprints unchanged, corpus
and evidence digests, and deterministic versus LLM-generated output digests:
`identical`, `expected_config_change`, `expected_evidence_change`,
`model_output_variance`, `unexpected_drift`, or `indeterminate`. Volatile fields
(run IDs, timestamps, paths, LLM budgets/costs, stage attempts, cached/resumed
flags, fetch timestamps) are excluded from canonical snapshot hashes so cached
resumes and repeated identical runs do not produce spurious diffs.

## Machine-Readable CLI Contracts

`synapse.contracts` defines strict versioned schemas and stable error codes
for `--json` output:

- Outer envelope `cli-json-v1` with `command`, `ok`, `data`, and `error`.
- Versioned payloads: `run-summary-v1`, `ingestion-jobs-v1`, `corpus-list-v1`,
  `local-run-v1`, `audit-export-v1`, `audit-verification-v1`, `diff-v1`,
  `evidence-trail-v1`, `eval-v1`, `pattern-eval-v1`, `collection-list-v1`,
  `collection-detail-v1`, `saved-paper-list-v1`, `tag-list-v1`,
  `note-list-v1`, `library-mutation-v1`, `export-result-v1`,
  `import-result-v1`, `deletion-dry-run-v1`, `deletion-audit-v1`,
  `backup-manifest-v1`, `backup-result-v1`, `backup-verification-v1`,
  `restore-result-v1`, `agent-tool-catalog-v1`, `agent-result-v1`,
  `agent-error-v1`, `claim-list-v1`, `claim-detail-v1`, `claim-mutation-v1`,
  `claim-history-v1`, `claim-sync-v1`, `claim-reconcile-v1`,
  `alert-baseline-v1`, `alert-comparison-v1`, `alert-record-v1`,
  `alert-list-v1`, `alert-mutation-v1`, `library-import-v1`,
  `library-export-v1`, `library-import-job-v1`,
  `library-import-list-v1`, `study-metadata-v1`,
  `study-metadata-list-v1`, `study-metadata-extraction-v1`,
  `evidence-quality-v1`, `conflict-severity-v1`,
  `falsification-summary-v1`, `evidence-calibration-v1`,
  `ontology-resolution-v1`, `ontology-mapping-v1`,
  `ontology-mapping-list-v1`, `ontology-catalog-v1`, and
  `ontology-validation-v1`.
- Stable error codes such as `run_not_found`, `invalid_audit_bundle`,
  `profile_override_invalid`, `collection_not_found`, `pipeline_failed`, and
  `audit_verification_failed`.
- Schema snapshots and golden payloads under `tests/fixtures/contracts/v1/`,
  validated with both Pydantic and JSON Schema.

Default human commands, exit codes, `--json-out` artifact copies, and
persisted report schemas remain backward compatible. `synapse config` remains
its legacy raw JSON settings output. Full details and the versioning /
deprecation policy are in [docs/contracts.md](docs/contracts.md).

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest
```

Tests run offline by default. Tests marked `live` hit external APIs and are
opt-in (`uv run pytest -m live`). The live smoke suite makes one small request
per source and is excluded from the default run and CI. Dashboard service and
`streamlit.testing.v1.AppTest` tests run in the default suite using temporary
SQLite databases and fake pipeline clients.

## Data Sources

- **PubMed E-utilities** (`clients/pubmed.py`): literature search and
  metadata/abstract retrieval. Batched EFetch requests, date-cutoff filters,
  and 3/10 requests-per-second spacing depending on API-key presence.
- **PubTator3** (`clients/pubtator3.py`): normalized entity annotations for
  PubMed PMIDs, with linked-entity aggregation, CURIE normalization, and
  recursive batch splitting on missing-PMID errors.
- **Europe PMC** (`clients/europepmc.py`): citation and reference lookups for
  secondary disjointness checks.

All clients share rate limiting, retry/backoff with `Retry-After` support, and
raw-response persistence in the `http_cache` table. Semantic Scholar and
OpenAlex were probed and deferred for the MVP; see
`docs/spikes/data-sources.md` for the investigation and measured API limits.

## Retrieval (Stage 1)

`core/retrieval.py` builds a repeatable two-sided corpus from one of three
retrieval modes:

- **`entity_pair`**: PubMed queries for entity A and entity C, plus a direct
  A∩C query (the default, unchanged behavior).
- **`seed_papers`**: explicit A-side and C-side seed papers identified by PMID
  or DOI (resolved via PubMed). Each side is expanded through bounded Europe PMC
  references and/or citations.
- **`hybrid`**: entity-pair queries plus A/C seed-paper expansion, merged with
  seeds first, then query hits, then deterministically ranked expansion
  candidates.

Seed expansion defaults to both backward references and forward citations, one
hop, and bounded breadth per lookup; all limits are configurable. Recursive
chasing (`core/citation_chase.py`) is breadth-first and deterministic with
depth (`max_hops`), per-hop frontier, global node/edge/lookup, and path caps;
sources are sorted and duplicate edges/cycles are deduplicated. Expansion
candidates respect publication-year bounds, while explicit seeds remain anchors
and emit a warning when outside bounds. The run manifest records raw seed
identifiers, resolved PMIDs and statuses, expansion directions/hops/counts and
truncation reasons, citation-graph edge/path counts, and retrieval warnings.

- Entity queries use quoted title/abstract phrases with optional synonyms and
  MeSH expansion; publication-year cutoffs map to paired PubMed date bounds.
- Breadth limits cap retrieved IDs and included papers deterministically;
  truncation flags are recorded.
- Direct A/C co-mention papers and overlap are excluded from both sides and
  persisted as `EXCLUDED` run papers where metadata is available.
- Citation chasing records canonical directed edges (`citing_pmid -> cited_pmid`)
  and traceable root-to-target discovery paths; edges include Europe PMC
  metadata and paths include per-step traversal direction (`references` or
  `citations`). Run-scoped graph and path rows are replaced idempotently on
  resume/retry and summarized under `runs.manifest["citation_graph"]`.
- Overlap and citation cross-link metrics determine a `disjoint`,
  `semi_disjoint`, or `connected` status. Cross-links are derived first from
  persisted citation-graph edges; bounded Europe PMC sampling remains a fallback
  only for papers not covered by the graph or runs without a citation graph.
  Bounded cross-corpus paths are persisted when the graph connects A and C
  corpora.
- Default entity-pair runs do not chase citations from entity-query roots;
  passing `--citation-chase-entity-roots` opts in to bounded root chasing and
  includes the new expansion settings in config fingerprints. Seed/hybrid mode
  fingerprints record the expanded constraint set and `seed-hybrid-v3`.
- **Similar Work** (`core/similar_work.py`) adds bounded co-citation,
  bibliographic-coupling, and optional embedding candidates as another Stage 1
  source. It runs bounded two-hop Europe PMC neighborhoods from per-side anchors
  (seeds and/or top query hits): bibliographic coupling follows
  `references -> citations` to papers sharing references, and co-citation
  follows `citations -> references` to papers cited together. Lookup/candidate
  caps, date filtering, overlap exclusion, method weights, and deterministic
  ranking are configurable; candidate rows and evidence are persisted in
  `similar_work_candidates` and summarized under `runs.manifest["similar_work"]`.
  Citation methods auto-enable for seed/hybrid modes and remain opt-in for
  entity-pair runs; embedding similarity uses an optional LiteLLM embedding
  model (`SYNAPSE_LLM__EMBEDDING_MODEL`) to rerank the bounded candidate pool
  and is skipped gracefully when unavailable. Paper embeddings are cached in
  `text_embeddings` by target kind/id, model, and content hash so repeated
  lookups and unchanged papers avoid provider calls; changed content or model
  invalidates only the affected cache entry (also see `core/embeddings.py`).
- Similar Work papers enter Stage 2/3 like any other Stage 1 corpus paper, so
  their entities flow into entity co-occurrence, bridge scoring, synthesis, and
  dossiers; paper-level similarity candidates remain available as provenance.
- Seed-only runs cannot run a direct entity co-occurrence query; the manifest
  marks `direct_cooccurrence_checked: false`, novelty scoring withholds the
  direct-absence component, and the dossier emits
  `direct_cooccurrence_unchecked`.
- The corpus `corpus_hash`/`scope_key` includes retrieval mode, normalized
  seeds, expansion settings, and final A/C PMIDs; the full manifest is stored
  in `runs.manifest`, normalized papers are upserted into `papers`, and run
  membership into `run_papers`.
- Fetched abstracts are also persisted as generic `document_sections` and
  `document_chunks` with source offsets when a document has no stored
  structure yet, providing the storage foundation for future PDF/full-text
  ingestion.

## Domain Profiles

Biomedical behavior is packaged as the first **domain profile** rather than
being hard-coded throughout the pipeline core. A profile defines:

- allowed document sources and default extractor/citation source;
- a versioned **concept schema** (concept types, default allowed types,
  identifier pattern);
- a versioned **claim schema** (relation vocabulary, semantic relation
  polarity/direction, and chain roles);
- a versioned **validation template** (prompt instructions, schema name, and
  required/optional validation sections with declarative `min_items` and
  `requires_evidence` rules) used by generic structured-plan verification;
- configurable **scoring dimensions** (confidence/novelty weights, critic issue
  penalties, rubric versions, bridge-scoring version) plus declarative
  confidence/novelty normalization specs and novelty status thresholds.

`src/synapse/domains/biomedical.py` registers `biomedical` as the default
profile, preserving existing PubTator3 concept types, protocol prompt wording,
rubric versions, scoring weights, and Swanson evaluation behavior.
`src/synapse/domains/engineering.py` adds the `engineering` profile used by
local corpus mode (technical concept types, engineering claim relations,
validation template, and scoring rubrics). Profiles are looked up through
`synapse.domains.registry`; a `RunConfig` selects one with `domain_profile`
(CLI: `--domain-profile biomedical`), can load a JSON/TOML profile with
`--domain-profile-file`, and can deep-merge nested overrides with repeatable
`--domain-profile-override` JSON objects. Non-default profiles and overrides
are included in config fingerprints and snapshots, while entity-pair biomedical
fingerprints remain unchanged. Domain/profile/schema versions, validation
templates, scoring-profile hashes, and novelty thresholds are recorded in
manifests and dossier/local-report provenance.

Generic document foundations live in `domains/base.py` (`SourceDocument`,
`DocumentSection`, `DocumentChunk`) and `core/documents.py` (deterministic
section/chunk helpers); `DocumentRepository` reads and writes sections/chunks
alongside the existing `papers` table.

## Entity Extraction (Stage 2)

`core/extraction.py` annotates a run's included A/C papers from PubTator3:

- Filters annotations using the active domain profile's default concept types
  (`GENE`, `CHEMICAL`, `DISEASE`, `PATHWAY` for biomedical) or explicit
  `allowed_concept_types`/`allowed_entity_types` overrides, and validates
  `PREFIX:ID` identifiers; skipped types and malformed identifiers are counted
  in the manifest.
- Upserts canonical entities and aliases (canonical name plus every distinct
  surface form retained by the PubTator3 client).
- Populates aggregated `mentions` for each paper/entity pair and rebuilds
  run-scoped `entity_cooccurrence` using the Stage 1 corpus scope key.
- Records concept-schema metadata, stage counts, missing annotations, and
  errors under `runs.manifest["entity_extraction"]` without changing the Stage 1
  manifest.
- Precision spot-check results and caveats are documented in
  `docs/validation/entity-extraction-spotcheck.md`.

## Claim Extraction (Optional Stage)

`core/claims.py` adds span-verified claim extraction for biomedical paper
abstracts and shares verification/aggregation logic with local corpus
extraction. It is **disabled by default** because every enabled paper batch is
an LLM call:

- Enable with `--claim-extraction` (or dashboard Run New → Advanced limits) and
  bound cost with `--max-claims-per-document` (default 20) and
  `--claim-max-batches-per-document` (default 4); `--no-claim-extraction`
  records explicit disablement. The global LLM call/token/cost budgets still
  apply.
- Extraction uses the `ClaimKnowledge` v2 schema (`claims-v2`,
  `biomedical-claims-v2`) with multiple evidence spans, polarity, and
  qualifiers. Every span is verified by `core/evidence.py` (exact match first,
  normalized fallback) and persisted to `document_claims`/`claim_evidence`.
- Per-paper cache markers in `claim_extraction_cache` are keyed by paper
  content hash, domain profile/version, prompt/schema version, and extraction
  limits, so unchanged papers reuse prior results without new LLM calls.
- Rejected items (ungrounded quotes, invalid predicates, empty fields,
  truncation) are preserved as warnings with per-code counts in
  `runs.manifest["claim_extraction"]`. Disabled runs still record an explicit
  completed stage manifest with `enabled: false`; default config fingerprints
  remain unchanged.

## Bridge Scoring (Stage 3)

`core/bridges.py` ranks candidate mediators shared by the run's A and C papers:

- Builds the bipartite `A–B–C` topic graph and a paper–entity graph in
  NetworkX, computing normalized A-paper-to-C-paper betweenness centrality.
- Scores each candidate with geometric-mean normalized frequency, background-
  aware PMI clamped to non-negative values, centrality, and a specificity
  penalty based on annotated background document frequency.
- Applies support thresholds, deterministic candidate caps, and tie-breaking by
  support then entity ID; writes the top-K to `run_bridges` with counts,
  component details, and sorted supporting PMIDs.
- Builds a bounded universal graph from run-corpus entity co-mentions and
  stored claims (aliases resolve to entity nodes; unmatched claim terms become
  `concept:` nodes), detects deterministic communities, and searches bounded
  simple bridge paths from A-side to C-side anchors with weighted scoring
  (edge support, evidence coverage, community crossing, specificity, brevity).
- Persists ranked paths idempotently to `bridge_paths` and records graph,
  community, anchor, truncation, and path provenance under
  `runs.manifest["bridge_scoring"]["bridge_paths"]`.
- Derives novelty flags from Stage 1 direct co-occurrence and citation links
  and records scoring constraints, counts, novelty, and corpus background stats
  in `runs.manifest["bridge_scoring"]`.
- Scoring formula version: `bridge-score-v1`; bridge path version:
  `bridge-path-v1`; universal graph version: `universal-graph-v1`.

## Grounded Synthesis (Stage 4)

`clients/llm.py` wraps LiteLLM for Pydantic structured outputs with bounded
retries/backoff, per-run call/token budgets, token/cost extraction, and
per-attempt provenance logging in `llm_calls`.

`core/synthesis.py` turns the top-ranked bridge into a cited draft hypothesis:

- Selects bounded run-corpus evidence per side, formats delimited evidence
  blocks, and prompts for typed `SynthesisOutput` chain steps with roles,
  direction, mechanism, per-step PMIDs, confidence, and rationale.
- Programmatically verifies chain structure plus every emitted PMID: must
  exist, belong to the run corpus, match the step's A/C side, mention the
  bridge entity, and ground any quoted text.
- Repairs failed verification output with error feedback, then runs an
  independent typed critic pass (`CritiqueOutput`); critic references are also
  verified.
- Persists accepted/revised verified hypotheses idempotently with full
  verification/critic/evidence dossier and records Stage 4 provenance in
  `runs.manifest["synthesis"]`. Verified prompt versions: `synthesis-v1`,
  `critic-v1`.

## Dossier & Scoring (Stage 5)

`core/scoring.py` computes deterministic, versioned confidence and novelty
scores with per-component breakdowns and inputs. Weights, critic issue
penalties, and rubric versions come from the active domain profile's scoring
configuration (`confidence-rubric-v1`, `novelty-rubric-v1` for biomedical).

`core/dossier.py` completes the hypothesis:

- Generates a typed validation plan using the active domain profile's
  validation template (`protocol-v1` for biomedical, covering models, cell
  lines, doses, controls, readouts, falsification criteria, timeline, and
  limitations). Every item links to causal-chain steps and cites only verified
  run-corpus PMIDs, with a bounded repair loop.
- Builds a schema-validated `Dossier` (`dossier-v1`) with scores, bridge
  network, causal chain, protocol, citation traceability table, verification
  and critic reports, model/prompt/rubric provenance, and domain/concept/claim
  schema versions.
- Renders deterministic Markdown from the validated dossier and writes
  `dossier.json` + `dossier.md` to `SYNAPSE_REPORT_DIR/<run_id>/`.
- Updates the existing hypothesis row in place with final scores, novelty
  status, protocol, and dossier, and records artifact hashes/paths in
  `runs.manifest["dossier"]`.

## Database

Synapse uses SQLAlchemy with SQLite for local runs (the same models can be
pointed at PostgreSQL via `SYNAPSE_DB__URL`). Initialize or upgrade the
database with Alembic:

```bash
uv run alembic upgrade head
```

Key tables:

- `papers` + `papers_fts` (FTS5 full-text search over title and abstract)
- `document_sections` and `document_chunks` (generic source document structure
  and provenance-preserving chunks, including local PDF page provenance)
- `ingestion_jobs`, `document_references`, `document_concepts`,
  `document_claims`, `claim_evidence`, `claim_extraction_cache`, and
  `local_runs` (local corpus queue, parsed references, grounded knowledge with
  verified evidence spans, per-paper extraction cache markers, and discovery
  runs/reports)
- `entities`, `entity_aliases`, and `mentions` (normalized Paper-to-entity links)
- `citation_edges` and `discovery_paths` (run-scoped citation graph edges,
  expansion/cross-corpus discovery paths, and step provenance)
- `bridge_paths` (run-scoped community-aware universal-graph paths with
  scores, community crossings, support provenance, and steps)
- `collections`, `saved_papers`, `collection_papers`, `tags`,
  `saved_paper_tags`, `collection_tags`, `notes`, `collection_runs`, and
  `collection_local_runs` (local library organization and run links)
- `similar_work_candidates` and `paper_embeddings` (run-scoped Similar Work
  candidate evidence and legacy per-paper embedding cache)
- `text_embeddings` (generic content-hash-aware embedding cache keyed by target
  kind/id and model for papers, chunks, queries, and documents)
- `entity_cooccurrence` (materialized, scope-keyed bridge pair counts)
- `runs`, `run_papers`, `run_bridges`, and `hypotheses` (pipeline outputs;
  `runs`/`local_runs` also carry nullable audit bundle path/hash/schema metadata
  added by migration `0014`)
- `http_cache` and `llm_calls` (raw API responses and prompt/model provenance)

SQLite connections enable foreign keys, a busy timeout, and WAL journaling.
Schema changes are made by editing `src/synapse/db/models.py` and generating a
migration:

```bash
uv run alembic revision --autogenerate -m "describe change"
# review the generated file under migrations/versions/ before applying
uv run alembic upgrade head
```

FTS5 tables and their triggers are managed manually in migrations and excluded
from autogenerate. Tests apply migrations to temporary SQLite files.

## Configuration

Settings are loaded from environment variables and `.env` using the
`SYNAPSE_` prefix. Nested settings use `__`, for example:

```bash
SYNAPSE_DB__URL=sqlite:///./data/synapse.db
SYNAPSE_PUBMED__API_KEY=...
SYNAPSE_LLM__MODEL=gpt-4o-mini
SYNAPSE_LLM__API_KEY=...        # optional: keep the provider key in .env
SYNAPSE_REPORT_DIR=./data/reports
SYNAPSE_INGESTION__UPLOAD_DIR=./data/uploads
```

Local corpus limits are configurable under `SYNAPSE_INGESTION__*`:
`MAX_UPLOAD_BYTES` (default 50 MiB), `OCR_MIN_CHARS` (40),
`CHUNK_CHARS`/`CHUNK_OVERLAP` (1200/200), `MAX_CHUNKS_PER_DOCUMENT` (200),
`EXTRACTION_BATCH_CHARS`/`EXTRACTION_BATCH_CHUNKS` (6000/8),
`MAX_BATCHES_PER_DOCUMENT` (20), `MAX_CLAIMS_PER_DOCUMENT` (200),
`MAX_EVIDENCE_CHUNKS` (8), `SEMANTIC_RETRIEVAL_WEIGHT` (0.35),
`SEMANTIC_MIN_SIMILARITY` (0.0), `SEMANTIC_EDGE_MIN_SIMILARITY` (0.5),
`SEMANTIC_MAX_NEIGHBORS` (5), `SEMANTIC_MAX_CHARS` (6000), `MAX_BRIDGES` (10),
`MAX_PATTERNS` (30), `MAX_HYPOTHESES` (3), and `MAX_SYNTHESIS_CHARS` (5000).

See `.env.example` for the full list.

### LLM Providers

Synapse calls models through LiteLLM, so provider selection is controlled by
`SYNAPSE_LLM__MODEL` and the provider credential. You can either export the
provider's standard environment variable or set `SYNAPSE_LLM__API_KEY` to pass
an explicit key to LiteLLM (including when the key is stored in `.env`).
`SYNAPSE_LLM__API_BASE` is optional for OpenAI-compatible endpoints.

**Google Gemini** (Google AI Studio API key, not Vertex AI):

```bash
SYNAPSE_LLM__MODEL=gemini/gemini-3.1-flash-lite
SYNAPSE_LLM__API_KEY=your-gemini-api-key
# or: export GEMINI_API_KEY=your-gemini-api-key
```

Recommended Gemini default: `gemini/gemini-3.1-flash-lite`.
Keep the `gemini/` prefix: LiteLLM treats an unprefixed Gemini model as Vertex
AI, which requires GCP credentials. For Gemini 3+ models, Synapse omits
`temperature` because Google/LiteLLM deprecate it; move sampling guidance into
system instructions if needed.

**OpenCode Go** (Go/Go Plus subscription API key from OpenCode Console):

```bash
SYNAPSE_LLM__MODEL=opencode_go/deepseek-v4.1-flash
SYNAPSE_LLM__API_KEY=your-opencode-api-key
# or: export OPENCODE_API_KEY=your-opencode-api-key
```

Use the `opencode_go/` prefix with model IDs from the OpenCode Go catalog, for
example `opencode_go/deepseek-v4.1-flash` or `opencode_go/glm-5.3-flash`. A
subscription login inside the OpenCode coding app does not authenticate
LiteLLM; use an API key from the OpenCode Console. `OPENCODE_GO_API_KEY` is
also supported by LiteLLM. Leave `SYNAPSE_LLM__CRITIC_MODEL` unset to reuse the
same model for the critic pass. Set `SYNAPSE_LLM__EMBEDDING_MODEL` (for example
`text-embedding-3-small`) to enable cached embeddings for Similar Work and
local hybrid BM25+vector retrieval/semantic edges; when unset, embedding
methods are skipped with a manifest warning (Similar Work) or we keep lexical
BM25-only retrieval (local corpus) without failing the run.

## Project Layout

```text
docs/architecture.md   # detailed architecture diagram and run walkthrough
docs/spikes/           # written data-source spike findings
docs/validation/       # precision spot-check reports
migrations/            # Alembic migration environment and revisions
src/synapse/
├── __init__.py
├── config.py          # pydantic-settings configuration
├── contracts.py       # versioned CLI JSON envelopes, payload schemas, error codes
├── cli.py             # Typer CLI entry point
├── clients/
│   ├── base.py        # cached HTTP client, rate limiter, retry/backoff
│   ├── models.py      # client DTOs
│   ├── pubmed.py      # PubMed E-utilities client
│   ├── pubtator3.py   # PubTator3 annotation client
│   ├── europepmc.py   # Europe PMC citations/references client
│   └── llm.py         # LiteLLM structured-output client with budgets/logging
├── eval/
│   ├── cases.py       # golden Swanson cases and negative control
│   ├── pattern_cases.py # optional contradiction/gap/transfer benchmark cases
│   ├── metrics.py     # recovery, citation, novelty, cost metrics/report schema
│   ├── runner.py      # benchmark evaluation over PipelineRunner
│   └── report.py      # JSON/Markdown report writer
├── core/
│   ├── audit.py       # canonical audit bundles, hashing, verifier, DB consistency
│   ├── corpus_scope.py # collection/project corpus scope hashing and provenance
│   ├── evidence.py    # evidence-span verification and canonical claim keys
│   ├── diff.py        # canonical snapshots, deterministic diffs, reproducibility
│   ├── queries.py     # retrieval query builder and constraints
│   ├── seeds.py       # PMID/DOI seed normalization and expansion constraints
│   ├── citation_chase.py # bounded recursive references/citations chaser and paths
│   ├── citation_map.py   # deterministic citation-map graph, clusters, timeline layout
│   ├── evidence.py       # exact/normalized evidence-span verification and claim keys
│   ├── claims.py         # shared claim verification/aggregation and biomedical claim stage
│   ├── alerts.py         # deterministic alert snapshot hashing and delta classification
│   ├── library_formats.py # deterministic BibTeX/RIS/Zotero parsers, writers, sidecars
│   ├── study_metadata.py # grounded study metadata models, verification, aggregation, fallback
│   ├── evidence_calibration.py # quality, conflict severity, falsification calibration
│   ├── ontology.py    # deterministic normalization, catalogs, resolution, ambiguity
│   ├── embeddings.py     # cached embedding wrapper, cosine similarity, semantic edges
│   ├── communities.py    # deterministic shared greedy-modularity communities
│   ├── universal_graph.py # shared graph wrapper, community detection, summaries
│   ├── bridge_paths.py   # bounded community-aware bridge path search/scoring
- `bridge_paths` (run-scoped community-aware universal-graph paths with
  scores, community crossings, support provenance, and steps)
- `collections`, `saved_papers`, `collection_papers`, `tags`,
  `saved_paper_tags`, `collection_tags`, `notes`, `collection_runs`, and
  `collection_local_runs` (local library organization and run links)
│   ├── similar_work.py # co-citation, bibliographic-coupling, embedding candidates
│   ├── documents.py   # domain-neutral sectioning and deterministic chunking
│   ├── ingestion.py   # PDF/DOCX/Markdown/text parsing, OCR fallback, references
│   ├── local_corpus.py # grounded local extraction, graph, retrieval, synthesis helpers
│   ├── disjointness.py # overlap and citation cross-link metrics
│   ├── retrieval.py   # Stage 1 entity-pair/seed/hybrid retrieval and manifest persistence
│   ├── extraction.py  # Stage 2 PubTator3 entity extraction and aliases
│   ├── bridges.py     # Stage 3 bridge graph construction and scoring
│   ├── synthesis.py   # Stage 4 grounded synthesis, verifier, and critic
│   ├── scoring.py     # deterministic confidence/novelty rubrics
│   └── dossier.py     # Stage 5 protocol, dossier schema, Markdown, pipeline
├── pipeline/
│   ├── config.py      # RunConfig and canonical config fingerprint
│   ├── clients.py     # orchestrated client bundle (scoped cache, budgeted LLM)
│   ├── runner.py      # resumable/cached stage orchestration
│   └── logging.py     # Rich logging setup
├── domains/
│   ├── base.py        # domain-neutral schemas, document/chunk models, scoring profiles
│   ├── biomedical.py  # default biomedical domain pack
│   ├── engineering.py # engineering/scientific local-corpus domain pack
│   └── registry.py    # domain profile lookup/registration
├── agent/
│   ├── __init__.py
│   ├── audit.py       # redacted invocation audit events
│   ├── auth.py        # local bearer token and explicit scopes
│   ├── catalog.py     # tool spec and versioned catalog
│   ├── errors.py      # stable agent error/status mapping
│   ├── http_api.py    # optional stdlib local HTTP API + OpenAPI 3.1
│   ├── limits.py      # opaque cursors and truncation helpers
│   ├── mcp_server.py  # MCP-compatible JSON-RPC stdio server
│   ├── rate_limit.py  # per-token token-bucket limiter
│   ├── registry.py    # auth/scope/rate-limit/audit enforcement
│   ├── runtime.py     # shared engine/services and fake-provider hooks
│   ├── schemas.py     # strict versioned input/output models
│   └── tools.py       # bounded read/write/run tool handlers
├── services/
│   ├── __init__.py
│   ├── audit.py       # audit bundle export/verify service (no LLM/network)
│   ├── collection_scope.py # DB collection membership scope resolver
│   ├── claim_ledger.py # project claim ledger, links, transitions, history
│   ├── alerts.py      # deterministic alert baselines, comparisons, and feed service
│   ├── library_connectors.py # BibTeX/RIS/Zotero/PDF-folder import, dedupe, and export
│   ├── study_metadata.py # study metadata extraction/caching service and views
│   ├── calibration.py # evidence quality, conflict severity, falsification service
│   ├── ontology.py    # ontology catalog persistence, mapping, validation service
│   ├── backup.py      # validated SQLite online backup, verify, atomic restore
│   ├── deletion.py    # deletion dry-run manifests, tokens, cascade audit
│   ├── export.py      # redacted versioned workspace/library/run export/import
│   ├── diff.py        # read-only pipeline/local snapshot loading and diffs
│   ├── dashboard.py   # UI-facing run/dossier service layer (no Streamlit)
│   ├── library.py     # collections, saved papers, tags, notes, and run links service
│   └── local_corpus.py # upload queue, extraction, and local discovery service
└── db/
    ├── base.py        # declarative base, enums, UTC datetime type
    ├── engine.py      # engine factory, SQLite pragmas, session scope
    ├── models.py      # SQLAlchemy ORM models including document sections/chunks
    ├── migrations.py  # programmatic Alembic helpers
    └── repositories/  # paper, document, library, local corpus, entity, mention, run, cache repos
tests/                 # offline unit, integration, and dashboard AppTest suites
app/dashboard.py       # thin Streamlit dashboard over synapse.services
```
