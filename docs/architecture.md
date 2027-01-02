# Synapse Architecture

Synapse supports two discovery modes: the default **biomedical 6-stage
pipeline** over PubMed/PubTator3/Europe PMC (with optional claim extraction
disabled by default), and **local corpus mode** over
uploaded PDF/DOCX/Markdown/text documents using the engineering domain profile
without PubMed. Both share the CLI, Streamlit dashboard, LLM client, database,
and domain-profile abstractions.

## Local corpus architecture

```mermaid
flowchart LR
    UP["Upload PDF · DOCX · Markdown · text"] --> Q["ingestion_jobs queue<br/>hash dedupe · upload files"]
    Q --> PARSE["Parser + OCR fallback<br/>sections · chunks · page provenance<br/>metadata · references"]
    PARSE --> DOCS[("papers · document_sections<br/>document_chunks · document_references")]
    DOCS --> EXT["Bounded chunk batches<br/>engineering profile extraction"]
    EXT --> KN[("document_concepts<br/>document_claims")]
    DOCS --> GRAPH["Universal graph<br/>communities · bridge paths<br/>BM25/hybrid evidence"]
    KN --> GRAPH
    GRAPH --> PAT["Pattern detectors<br/>contradictions · gaps · transfers"]
    GRAPH --> SYN["Grounded local synthesis<br/>quote/chain + structured-plan verification"]
    PAT --> SYN
    SYN --> LR[("local_runs<br/>report.json · report.md")]
    LLM["LLMClient<br/>budgeted structured outputs"] --> EXT
    LLM --> SYN
```

### Local corpus flow

1. **Upload/queue** — `LocalCorpusService.enqueue_upload` validates media type and
   size, hashes content, deduplicates completed uploads, stores the file under
   `SYNAPSE_INGESTION__UPLOAD_DIR`, and inserts a pending `ingestion_jobs` row.
   `synapse corpus add/process`, `process_pending_jobs`, and the dashboard
   Corpus tab drain the queue.
2. **Parse** — `core/ingestion.py` parses PDF (PyMuPDF, with rendered-page
   Tesseract OCR fallback below `ocr_min_chars`), DOCX (`python-docx` with
   headings/tables), Markdown headings, and plain text. It records warnings,
   page counts, metadata, section/chunk offsets, page provenance, and parsed
   DOI/PMID/year/title references. `process_job` persists the uploaded document
   as a `papers` row (`PaperSource.MANUAL`, `source_id=<job id>`) and replaces
   its document structure and references transactionally.
3. **Extract knowledge** — chunks are grouped by extraction batch char/chunk
   caps and max batches per document. Each batch calls the domain profile's
   concept types and claim relations through `LLMClient.complete_structured`.
   `verify_batch_knowledge` drops invalid concept types, invalid predicates,
   and any item whose quote is not grounded in the referenced chunk. Exact
   matches are preferred, with a whitespace/case/Unicode-normalized fallback
   that maps verified quotes back to character offsets (`core/evidence.py`).
   Verified claim spans persist in `claim_evidence` with chunk/document offsets,
   quote hashes, and section/page provenance; claims also store deterministic
   keys, polarity, qualifiers, and canonical subject/object fields. Verified
   items are aggregated into per-document concepts and deduplicated claims
   (capped by `MAX_CLAIMS_PER_DOCUMENT`), with rejected-item warning counts and
   content-hash/profile/prompt/schema cache fingerprints stored in the job
   metadata marker.
4. **Local discovery** — `run_discovery` selects completed documents, ensures
   extraction, and loads all local concepts/claims/chunks. Optional cached
   embeddings (`core/embeddings.py`, `text_embeddings`) add semantic document
   edges and hybrid BM25+cosine chunk retrieval; when the embedding model is
   unset or the provider fails, lexical BM25 retrieval continues with explicit
   warnings. `build_local_graph` creates document nodes, concept nodes,
   document-concept edges, claim edges, and semantic document-similarity edges,
   computing weighted betweenness centrality, wrapping the graph in
   `core/universal_graph.py`, and detecting deterministic communities through
   `core/communities.py`. `relevant_concepts_and_bridges` ranks query-relevant
   concepts and cross-document bridges, and `find_local_bridge_paths` searches
   bounded evidence-scored paths (via `core/bridge_paths.py`) between relevant
   and bridge concept nodes. `core/patterns.py` applies the active domain
   profile's relation polarity semantics to detect evidence-backed
   contradictions, unclaimed co-occurrence gaps, and cross-domain transfer
   chains, bounded by `MAX_PATTERNS`. `synthesis_messages` prompts for a typed
   `LocalDiscoveryDraft`; `verify_synthesis_draft` enforces known concept
   chains (at least two distinct known concepts), exact quote/chunk grounding,
   and optional structured validation plans verified generically against the
   profile validation template (`core/validation.py`), dropping invalid
   hypotheses/evidence. Results are written to
   `local_runs` and `SYNAPSE_REPORT_DIR/local/<run_id>/report.json` + `report.md`
   with `communities`, `bridge_paths`, `patterns`, `pattern_version`,
   `graph.community_count`, and profile/validation/scoring provenance fields.

## Library, collections, notes, and reading lists

The local **Library** is a single-workspace organizational layer built with
additive tables (`0013_add_library_collections`) and no changes to retrieval or
run configuration:

- `collections` stores projects, collections, and reading lists through a
  `kind` field with optional soft archiving (`archived_at`); hard delete is
  explicit.
- `saved_papers` references any `papers.id` (PubMed or uploaded local
  document), `collection_papers` stores ordered membership, and
  `saved_paper_tags` / `collection_tags` join normalized `tags`.
- `notes` attach to exactly one of collection, saved paper, pipeline run, or
  local run using nullable FKs plus a CHECK constraint.
- `collection_runs` and `collection_local_runs` link pipeline/local runs with
  distinct foreign keys; links are idempotent and do not alter cached runs.
- `LibraryService` owns all transactional CRUD and summary/detail projection;
  CLI `synapse collections ...`, the dashboard **Library** tab, and contextual
  dashboard run controls call this service. The dashboard app remains thin and
  imports only Streamlit and `synapse.services`.

## Safe export, backup, and deletion audit

`services/export.py` implements the versioned `synapse-export-v1` archive
(`manifest.json`, `data/records.json`, optional `artifacts/...`) for workspace,
library, and single pipeline/local run scopes. Serialization recursively redacts
secret-like keys, removes machine-specific config paths, excludes raw LLM
`llm_calls` payloads unconditionally, and excludes `http_cache` unless explicitly
opted in (URL query parameters, structured params, and text/JSON bodies are
still redacted). Zip extraction rejects absolute/traversal paths, symlinks,
duplicates, encryption, excessive entries/size, and unsafe compression ratios;
writes are atomic with `0600` permissions and fixed timestamps. Import validates
manifest schema version, file/payload checksums, columns/types, and FK closure
before performing a single transaction; IDs, timestamps, positions, notes,
tags, and links are preserved and default conflicts fail with zero writes.

`services/deletion.py` computes deterministic `deletion-dry-run-v1` manifests
for collections, saved papers, tags, notes, pipeline runs, and local runs with
exact affected/retained table row IDs and a state fingerprint/confirmation
token. Execution recomputes the manifest inside the delete transaction; missing,
wrong, or stale tokens fail without mutation. Cascades rely on SQLite foreign
keys, followed by `PRAGMA foreign_key_check` and target-absence verification;
run artifacts and uploaded local documents are retained unless explicitly
deleted. Legacy `LibraryService` CRUD remains, while CLI hard deletes and the
dashboard danger zone use the dry-run/token flow.

`services/backup.py` uses SQLite's online backup API to capture consistent WAL
snapshots and writes a companion `backup-manifest-v1` (`0600`) with SHA-256,
size, schema revision, and core table counts. Verification checks manifest,
size/checksum, SQLite header, `integrity_check`, `foreign_key_check`, known
schema revision, and counts. Restore verifies before touching the target,
copies to a temporary file, runs Alembic migrations for older revisions,
rejects newer-than-head backups, revalidates integrity/FKs/counts, and
atomically replaces the target only when `--replace` is explicit (cleaning WAL
sidecars). No new database migration is required.

## Local agent API (MCP and optional HTTP)

`synapse.agent` exposes existing services through a strict versioned tool
catalog (`agent-tool-catalog-v1`) with no new runtime dependencies:

- `schemas.py` defines `extra="forbid"` input/output models, cursor-bound list
  pages, versioned result/error envelopes, and tool schemas shared by MCP and
  OpenAPI. List limits are capped at 100 and response bytes at the configured
  budget with explicit `truncated` metadata.
- `auth.py` verifies one local bearer token with constant-time comparison and
  enforces explicit `read`/`write`/`run` scopes. HTTP binds to loopback by
  default and refuses remote binds without an explicit opt-in; no wildcard CORS
  is enabled.
- `rate_limit.py` is a thread-safe per-token token bucket with injectable
  clock; `audit.py` persists redacted metadata (token fingerprint, argument
  hash, duration, result bytes, status) to `agent_audit_events` (migration
  `0015`) and never raw tokens/arguments/results.
- `tools.py` wraps library, local-corpus, dashboard/dossier, evidence-trail,
  diff, audit, validation-plan, and run services. Destructive operations are
  excluded; `run_pipeline`/`run_local_discovery` require explicit LLM call and
  cost budgets and accept injected fake provider factories for offline tests.
- `mcp_server.py` implements MCP initialize/tools/list/tools/call over stdio
  with stdout reserved for JSON-RPC, while `http_api.py` serves `/healthz`,
  `/openapi.json`, `/v1/tools`, and `POST /v1/tools/<tool>` with stable HTTP
  status mapping and `Retry-After` for rate limits. `build_openapi_schema`
  generates OpenAPI 3.1 from the same Pydantic models used by MCP.

## Collection-scoped discovery runs

P1.2 adds opt-in corpus scoping without changing default runs:

- `core/corpus_scope.py` defines immutable `collection-scope-v1` snapshots,
  membership hashes, and scope fingerprints. `services/collection_scope.py`
  resolves active collections/projects (`collection_id` or `project_id`,
  mutually exclusive) from saved-paper membership plus completed local
  ingestion jobs, with explicit eligible/excluded/warning metadata.
- `RunConfig.collection_scope` is optional. When absent, the pipeline
  fingerprint payload, `corpus_hash`, manifest, and dossier remain unchanged;
  when present, `collection_scope` participates in both fingerprint and
  corpus hash. `RetrievalStage` filters all candidate streams to eligible
  PubMed collection members before fetching/caps, records scope provenance in
  the manifest, adds scope to `Dossier.query.corpus`, and fails if no eligible
  papers remain. Uploaded manual documents are explicitly excluded from
  biomedical pipeline scope.
- `LocalCorpusService.run_discovery` accepts collection/project scope, selects
  only collection local documents, rejects out-of-scope explicit document IDs,
  persists `scope_collection_id`/`scope_fingerprint`/`scope_provenance` on
  `local_runs` (migration `0016`), and emits optional `collection_scope` in
  `LocalDiscoveryReport`/Markdown plus local audit config. Legacy reports
  without the field validate unchanged.
- Pipeline/local run creation idempotently inserts `collection_runs` /
  `collection_local_runs` links. CLI (`run`/`corpus run`) and dashboard Run New
  / Corpus tabs expose opt-in scope selectors and provenance indicators.

## Longitudinal claim ledger

`services/claim_ledger.py` implements a project/collection-scoped scientific
claim memory on top of canonical `compute_claim_key` identities. Migration
`0017` adds `ledger_claims`, `ledger_claim_evidence`, `ledger_claim_links`, and
`ledger_claim_status_events`, plus a `ledger_claim` target on `notes`.

- Evidence links use explicit supporting/opposing/context stance and point at
  extracted `DocumentClaim`/`ClaimEvidence` rows from collection papers.
  Target links cover saved papers, papers, runs, local runs, hypotheses, and
  local-run patterns with FK cascades.
- Statuses (`proposed`, `supported`, `contested`, `validated`, `rejected`,
  `stale`) follow an explicit transition matrix; transitions require a reason,
  validation requires supporting evidence without opposing evidence, and every
  transition appends a hash-chained review event with evidence-count snapshot.
- `ClaimLedgerService` provides canonical create/list/show, evidence and
  target linking, reviewer notes, status transitions, history verification,
  idempotent document-claim/run/pattern sync, and reconciliation that marks
  evidence-dependent claims stale when sources are removed/changed.
- Archived collections are read-only for ledger mutations. Collection deletion
  cascades the full ledger; paper/run deletion cascades links/evidence while
  keeping the claim for explicit review. Export, deletion dry-run impacts, and
  backup table counts include the new tables. CLI `synapse claims ...` and the
  dashboard **Claims** tab expose filtering, links, notes, review transitions,
  history verification, sync, and reconcile.

## New-evidence alerts and deltas

`core/alerts.py` provides deterministic `alert-baseline-v1` snapshot hashing,
config/provenance compatibility checks, exact quote-hash validation, stable
content-based alert keys, and pure delta classification.
`services/alerts.py` builds collection/project and query/run snapshots from
saved/uploaded documents, extracted claims and evidence spans, claim-ledger
state, and local-run patterns; snapshot hashes exclude volatile timestamps, run
IDs, cache flags, local paths, and input ordering.

Migration `0018` adds `alert_baselines`, `alert_comparisons`, and
`alert_records`. Baselines are immutable and idempotent per `(scope_key,
snapshot_hash)`; comparisons are idempotent per `(baseline_id,
new_snapshot_hash)`, and alert records carry exact evidence quotes/locators,
provenance, deterministic `alert_key` deduplication, and
`open`/`acknowledged`/`dismissed` lifecycle fields. Delta classification emits
new supporting/opposing evidence, contradictions, filled/resolved gaps, new
transfer candidates, and changed/retracted/removed source documents. Config or
profile incompatibility raises `alert_config_incompatible` rather than
misclassifying semantic changes, and optional `--refresh` stores a new baseline
without mutating old snapshots.

Archived collections remain read-only for baseline capture, comparison, and
review mutations while historical alerts stay readable. Collection deletion
cascades baselines/comparisons/records with exact deletion dry-run impacts;
paper/run deletion retains historical alerts. Workspace/library export/import
includes the tables. CLI `synapse alerts ...` and `synapse audit diff` plus the
dashboard **Alerts** tab expose baseline/compare/feed/review workflows.

## Library import/export connectors

`core/library_formats.py` provides deterministic pure-Python BibTeX, RIS, and
Zotero-compatible JSON parsers/writers plus versioned `library-connector-v1`
sidecar metadata. Parsers normalize DOI/PMID/authors/years, support encoding
fallback, emit warning-bearing records for malformed/partial entries, and render
stable output with keywords/tags and metadata fields.

`services/library_connectors.py` implements idempotent import/export:

- Dedupe resolves existing papers by normalized DOI, PMID, title+abstract
  content hash, then deterministic imported source key; identifier/title
  conflicts become reported `conflict` entries instead of silent overwrites.
- Import jobs and per-entry provenance are persisted in migration `0019` tables
  `library_import_jobs` and `library_import_entries`; original bibliographic
  fields are stored in `paper_bibliographic_metadata` (papers remain
  `PaperSource.MANUAL` with deterministic `import:<format>:<hash>` source IDs).
- Repeated imports reuse existing paper/saved-paper/membership/tag/note records.
  BibTeX/RIS exports emit a deterministic sidecar preserving collection
  membership, collection/paper tags, and notes; Zotero JSON preserves them in
  envelope/tag fields.
- PDF/document-folder import deterministically walks files, reuses
  `LocalCorpusService` parsing (no LLM/network), dedupes identical bytes by
  content SHA-256, and merges parsed DOI/PMID matches into an existing
  bibliographic paper when the target has no document content; otherwise it
  records a conflict.
- Export archives include connector tables and referenced papers; collection
  deletion sets import-job `collection_id` to null while retaining audit history.
  CLI `synapse library import/export/imports/show-import` and the dashboard
  Library connector section expose the workflow.

## Study design and quality metadata

`core/study_metadata.py` defines strict `study-metadata-v1` extraction models,
profile-driven value normalization, span verification via
`locate_chunk_evidence_span`, deterministic aggregation, and offline pattern
fallback. Missing fields become explicit `not_reported` states; conflicting
values become `conflict` states with sorted candidates and all evidence spans.
Ungrounded or invalid candidates are dropped with warning codes.

`services/study_metadata.py` extracts/caches metadata per paper using migration
`0020` tables `study_metadata_records`, `study_metadata_fields`, and
`study_metadata_evidence`. Deterministic profile patterns (and optional
publication-type metadata fallback) run offline by default; LLM extraction is
explicit opt-in (`fallback_only=False` / `--use-llm`) with bounded batches,
untrusted-text instructions, strict draft schema, and empty-result pattern
fallback. Evidence trail document views include optional compact study metadata
summaries; workspace/library export/import includes the tables; CLI
`study-metadata show/list/extract` and `corpus extract-metadata` plus the
dashboard Corpus document panel expose extraction and provenance. Confidence
scoring supports an optional disabled-by-default `study_quality` component
with profile-configurable weight, required fields, penalties, and explicit
score-component inputs/explanations.

## Evidence calibration and conflict severity

`core/evidence_calibration.py` implements profile-driven `EvidenceQualityAssessment`,
`ConflictSeverityAssessment`, and `FalsificationSummary` models. Quality combines
P2.1 study metadata/state coverage and study-type weights, source/publication-type
weights, explicit reference-year recency half-life, normalized retraction/erratum
status, and available citation-context counts; missing/unknown inputs are listed
and penalized. Conflict severity combines quality of both sides, weighted balance,
document breadth, metadata-conflict bonus, and retraction/unknown penalties into
deterministic components, side assessments, and disagreement summaries.
Falsification summaries derive ordered bounded signals from confidence-drop
thresholds, conflict severity, retracted/missing/low-quality sources, unknown
fields, and validation-plan falsification criteria.

`services/calibration.py` resolves persisted paper/study/ingestion/citation
inputs, computes/caches assessments in migration `0021` tables
`evidence_quality_assessments`, `conflict_severity_assessments`, and
`falsification_summaries` keyed by profile/input hashes, and exposes paper quality,
local/pipeline contradiction severity, and run/paper falsification summaries.
Confidence scoring supports an optional `evidence_calibration` component whose
weight comes from `EvidenceCalibrationSpec` and whose inputs list assessment
scores/hashes/missing inputs; defaults remain disabled for backward
compatibility. CLI `synapse calibration quality|conflicts|falsification|show`,
dashboard Evidence Trail/Corpus panels, and library/workspace export expose the
breakdowns and provenance.

## Ontology normalization and mapping

`core/ontology.py` implements deterministic normalization (NFKC, casefold,
punctuation/whitespace), immutable profile catalogs, validation (ontology
prefixes, duplicate IDs/aliases, replacement targets/cycles, override
references/conflicts), and surface resolution. Resolution matches canonical IDs,
preferred labels, aliases, and manual overrides; equal/near-equal candidates
are marked `ambiguous` with sorted candidates unless the profile explicitly
selects `highest_confidence`. Manual overrides carry source/reason provenance
and record conflicting automatic candidates. Deprecated terms expose replacement
provenance and optionally follow active replacements, archived terms map only
with explicit opt-in, and removed terms never map. Every resolution includes a
deterministic mapping key and profile/config/ambiguity provenance.

`services/ontology.py` persists profile terms/aliases and mapping records in
migration `0022` tables `ontology_terms`, `ontology_aliases`, and
`ontology_mappings`, keyed idempotently by target, mapping profile hash, and
input hash. `map_paper` maps document concepts, claim subjects/objects,
entity names/aliases, and paper MeSH terms; `map_run` maps paper targets for
pipeline/local runs plus local-report pattern concepts. Canonical IDs and
provenance live in separate mapping rows, so source surface forms, quotes,
evidence spans, and existing graph/claim/pattern keys remain unchanged.
Catalog/mapping validation, listing, and filtering are exposed through CLI
`synapse ontology ...` contracts and the dashboard Corpus panel.

## Universal graph and discovery

The shared discovery layer is domain-neutral and reused by Stage 3 biomedical
runs and local corpus mode:

- `core/universal_graph.py` wraps NetworkX graphs with deterministic node/edge
  attribute merging, labels, community assignment, and compact summaries.
- `core/communities.py` provides deterministic greedy-modularity communities
  with connected-component fallback and stable community IDs; citation-map
  clustering uses the same helper.
- `core/bridge_paths.py` performs bounded simple-path search between anchor
  sets with hop/frontier/node/edge/path caps, symmetric deduplication, weighted
  scoring (edge support, evidence coverage, community crossing, specificity,
  brevity), and truncation reasons. Stage 3 persists ranked paths in
  `bridge_paths` and records graph/community/anchor provenance under
  `runs.manifest["bridge_scoring"]["bridge_paths"]`.
- `core/patterns.py` detects evidence-backed contradictions (relation/claim
  polarity conflicts), gaps (co-occurring concepts without direct claims), and
  cross-domain transfer chains across documents/communities.
- `core/validation.py` verifies generic structured validation plans against
  profile validation templates, linked chain steps, PMIDs, and grounded
  document/chunk evidence.

Local discovery reports expose these results in JSON/Markdown, and the
dashboard **Corpus** tab renders local report provenance, graph metrics,
communities, bridge paths, patterns, and structured plans. The **Provenance**
tab renders scoring/validation provenance plus universal-graph and bridge-path
summaries for pipeline runs.

## Canonical audit bundles and verification

`core/audit.py` provides a deterministic `audit-bundle-v1` artifact shared by
both discovery modes. Completed pipeline runs write
`SYNAPSE_REPORT_DIR/<run_id>/audit_bundle.json`; completed local runs write
`SYNAPSE_REPORT_DIR/local/<run_id>/audit_bundle.json`. The bundle contains
subject identity/status and fixed run timestamps, package/pipeline/profile
provenance, sanitized config with volatile paths removed and secret-like keys
redacted, deterministic corpus/document inputs with content hashes, a compact
summary, relative-filename artifact hashes/sizes, and deterministic
evidence-reference digests built from artifact quote locators/hashes. Hashed
content never includes export timestamps or machine paths:
`bundle_hash = sha256(canonical_json(bundle without bundle_hash))`.

Verification is LLM-free and network-free, available through
`synapse audit export|verify|verify-bundle` and `services.audit.AuditService`.
It checks schema version, canonical bundle hash, completed subject, required
artifacts and sizes/hashes, evidence digest and quote hashes, summary and
provenance consistency recomputed from the JSON artifact, local config hash,
and optional database consistency (run config hash, dossier manifest artifact
hashes, persisted audit bundle path/hash/schema metadata). Pipeline generation
hooks run after dossier materialization for fresh, resumed, cached, and
rematerialized runs; local generation hooks run after report writing. Failures
surface specific codes such as `artifact_hash_mismatch`,
`bundle_hash_mismatch`, `evidence_digest_mismatch`,
`db_manifest_hash_mismatch`, and `db_bundle_metadata_mismatch`. Migration `0014`
adds nullable audit metadata columns to `runs` and `local_runs` without
changing existing dossier/local report schemas or config fingerprints; legacy
completed runs can be exported explicitly with `synapse audit export`.

## Evidence trail API and drill-down

`services/evidence_trail.py` adds the read-only `evidence-trail-v1` contract
exposed as `DashboardService.get_evidence_trail()` and
`LocalCorpusService.get_evidence_trail()`. It resolves bounded roots for
pipeline chain steps, protocol citations, extracted claims, bridges, and
bridge paths, plus local hypotheses, structured plan items, detected patterns,
bridge candidates, bridge paths, and claims. Every record links to a bounded
quote with SHA-256 hash, stored chunk/page/offset location and verification
method/status, document metadata, optional claim details, graph edge/node/
community/path context, and explicit issues. Quote grounding uses the same
`core.evidence` span locators as extraction/validation; protocol/PMID-only
citations stay visible as `missing_quote`, unmatched quotes as `unverified`,
and missing documents/chunks/claims as `dangling_reference` (reported in the
view and raised when `strict_dangling=True`).

Trail queries enforce `max_roots`, `max_evidence_per_root`,
`max_total_records`, `max_total_chars`, and `max_quote_chars` with
deterministic ordering and truncation reasons; truncating quote text preserves
the full quote hash. Local graph context is derived from persisted report
communities/bridge paths/bridges/patterns rather than recomputing the graph,
and older reports without graph details surface a `graph_unavailable` issue.
The dashboard **Evidence Trail** tab and local **Corpus** evidence section
render these models through `synapse.services` only, with no LLM/network calls
and no changes to dossier/local report schemas or database migrations.

## Run diff and reproducibility checks

`core/diff.py` defines canonical `diff-v1` snapshots, keyed recursive diff
models, and reproducibility assessment; `services/diff.py` loads volatile-free
snapshots from completed pipeline/local runs and exposes
`DashboardService.diff_runs()` / `LocalCorpusService.diff_runs()`. Snapshots
separate config/profile, evidence (corpus hashes, papers/documents, claims,
citations, quote hashes), deterministic model output (scores, bridges, bridge
paths, communities, patterns, verification), and LLM-generated output
(hypotheses, protocols/structured plans, summaries, warnings). List collections
are normalized to stable keys, while run IDs, timestamps, paths, budgets,
stage attempts, costs, cached/resumed flags, and raw artifact checksums are
excluded from reproducibility hashes; raw artifact checksum deltas are reported
separately as informational.

Diff reports expose `config_changes`, `evidence_changes`, and
`model_output_changes` with bounded before/after values and full SHA-256 hashes,
deterministic ordering/truncation, and a reproducibility status: `identical`,
`expected_config_change`, `expected_evidence_change`, `model_output_variance`,
`unexpected_drift`, or `indeterminate`. Existing `RunConfig.fingerprint()`
values are reused unchanged. CLI `synapse diff` and the dashboard **Compare**
tab present pipeline or local run comparisons through the service layer only.

## Machine-readable CLI contracts

`contracts.py` defines strict versioned JSON output models and a shared
`cli-json-v1` stdout envelope (`command`, `ok`, `data`, `error`) used by opt-in
`--json` CLI modes. Payload schemas cover pipeline/local runs, ingestion jobs,
audit export/verification, diffs, evidence trails, evaluation/pattern reports,
and library collection/saved-paper/tag/note/mutation views. Stable error codes
and exit-code semantics live in a central registry documented in
`docs/contracts.md`; schema snapshots and golden payloads live under
`tests/fixtures/contracts/v1/` and are validated with Pydantic and JSON Schema.
Default human output, existing artifact schemas, and `--json-out` artifact
copies remain unchanged; `synapse config` retains its legacy raw settings JSON.

## Detailed architecture

```mermaid
flowchart TB
    subgraph Interfaces["Interfaces"]
        CLI["synapse CLI<br/>config · run · eval"]
        UI["Streamlit dashboard<br/>app/dashboard.py"]
        EVAL["EvaluationRunner<br/>synapse eval"]
    end

    subgraph Config["Configuration"]
        ENV[".env + environment<br/>SYNAPSE_* settings"]
        RC["RunConfig<br/>scientific inputs + budgets<br/>config fingerprint"]
    end

    subgraph AppLayer["Application layer"]
        SVC["DashboardService<br/>reads · validation<br/>background jobs · cancellation"]
        RUN["PipelineRunner<br/>cache · resume<br/>stage orchestration"]
    end

    subgraph Clients["Source clients"]
        HTTP["PubMed · PubTator3 · Europe PMC<br/>rate limits · retries · HTTP cache"]
        LLMC["LLMClient / LiteLLM<br/>structured outputs · budgets<br/>retries · call logs"]
    end

    subgraph Stages["Five-stage pipeline"]
        S1["1 Retrieval<br/>A/C corpora · exclusions<br/>disjointness · citations"]
        S2["2 Entity extraction<br/>entities · aliases · mentions<br/>co-occurrence"]
        S3["3 Bridge scoring<br/>frequency · PMI · centrality<br/>specificity · top-K"]
        S4["4 Grounded synthesis<br/>verified causal chain<br/>+ critic"]
        S5["5 Dossier<br/>scores · protocol<br/>citations · provenance"]
    end

    subgraph Storage["Persistence"]
        DB[("SQLite / PostgreSQL<br/>papers · document_sections/chunks<br/>entities · mentions · cooccurrence<br/>citation_edges · discovery_paths<br/>similar_work_candidates · paper_embeddings · text_embeddings<br/>runs · run_papers · run_bridges · bridge_paths<br/>hypotheses · http_cache · llm_calls")]
        ART["Report artifacts<br/>SYNAPSE_REPORT_DIR/run_id/<br/>dossier.json · dossier.md"]
        REPORT["Evaluation report<br/>evaluation_report.json/.md"]
    end

    subgraph External["External services"]
        PUBMED["PubMed E-utilities"]
        PUBT["PubTator3"]
        EPMC["Europe PMC"]
        LLMP["LiteLLM provider<br/>OpenAI · Gemini · OpenCode Go · ..."]
    end

    ENV --> CLI
    ENV --> UI
    ENV --> EVAL
    UI --> SVC
    SVC -->|read runs and dossiers| DB
    SVC -->|start / cancel job| RUN
    RUN --> RC
    CLI --> RUN
    EVAL --> RUN
    EVAL --> REPORT

    RUN --> S1
    S1 --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5

    S1 --> HTTP
    S2 --> HTTP
    S4 --> LLMC
    S5 --> LLMC
    HTTP <-->|cache responses| DB
    HTTP --> PUBMED
    HTTP --> PUBT
    HTTP --> EPMC
    LLMC --> LLMP
    LLMC -->|call provenance| DB

    S1 -->|manifest · papers| DB
    S2 -->|manifest · entities/mentions| DB
    S3 -->|manifest · bridges · bridge paths| DB
    S4 -->|hypothesis| DB
    S5 -->|final dossier| DB
    RUN -->|run + stage status| DB
    S5 --> ART
```

## How a run works

### 1. Configuration and run identity

Settings come from `SYNAPSE_*` environment variables and `.env`. A `RunConfig`
captures entities, retrieval limits, bridge/synthesis/dossier constraints,
model names, and output directory. `RunConfig.fingerprint()` hashes the
scientific inputs, model/critic model, pipeline version, and prompt/rubric
versions; budgets and output path are excluded.

`PipelineRunner` looks for an existing run with the same config hash:

- **Completed and valid** → reuse the cached run, rewrite dossier artifacts,
  and skip all external calls.
- **Failed, cancelled, or incomplete** → resume from the first incomplete
  stage.
- **`--force`** → create a new run.

Stage state, attempts, errors, timestamps, manifests, and run status are
persisted in the database.

### 2. Clients

PubMed, PubTator3, and Europe PMC clients use shared HTTP caching, rate
limiting, retries, and backoff. `LLMClient` wraps LiteLLM for structured
Pydantic outputs, retries, call/token/cost budgets, cancellation checks, and
`llm_calls` provenance. Configuration can point at OpenAI, Gemini, OpenCode Go,
or another LiteLLM-compatible provider.

### 3. Stage 1 — Retrieval

Stage 1 supports entity-pair queries, explicit A/C seed-paper groups (PMID or
DOI), and a hybrid of both. Seed papers are expanded through bounded Europe PMC
references/citations using `core/citation_chase.py`: a deterministic
breadth-first chaser with configurable hop depth, per-hop frontier breadth,
global node/edge/lookup caps, and path caps. Expansion candidates respect
publication-year bounds while explicit seeds are retained with a warning when
out of range. Canonical citation edges (`citing_pmid -> cited_pmid`) and
traceable discovery paths are persisted in `citation_edges` and
`discovery_paths`; bounded cross-corpus paths are recorded when the graph links
A and C corpora. Direct A/C co-mention papers are excluded from both corpora.
Metadata and abstracts are fetched, bounded cross-citations are checked first
against the persisted citation graph with Europe PMC sampling as fallback for
uncovered papers, and overlap/disjointness metrics are computed. Seed-only runs
mark direct co-occurrence as unchecked in novelty scoring. Normalized papers
and abstract sections/chunks (offset-preserving generic document structure) are
persisted, along with run membership, corpus scope key/hash, seed
resolution/expansion provenance, and the retrieval manifest. Entity-pair roots
can opt in to bounded citation chasing while defaults preserve existing
biomedical fingerprints. Similar Work adds bounded co-citation and
bibliographic-coupling candidates from two-hop Europe PMC neighborhoods
(`references -> citations` or `citations -> references`), persists method-level
evidence in `similar_work_candidates`, and optionally reranks the bounded
candidate pool with LiteLLM embeddings cached by target id/model/content hash in
`text_embeddings` (`core/embeddings.py`); selected candidates merge into the
same A/C corpora so Stages 2/3 entity extraction and bridge scoring apply
unchanged.

### 4. Stage 2 — Entity Extraction

PubTator3 annotates included papers. Stage 2 filters concepts using the active
domain profile's concept schema (or explicit overrides), upserts entities,
aliases, and mentions, and rebuilds scope-keyed co-occurrence. Concept-schema
metadata is recorded in the stage manifest.

#### Optional claim extraction (`core/claims.py`)

After entity extraction, the pipeline runs a `claim_extraction` stage that is
disabled by default to avoid implicit LLM cost. When enabled
(`--claim-extraction`), bounded abstract chunk batches call the LLM with the
`ClaimKnowledge` v2 schema, verify every quote with `core/evidence.py`, persist
claims/evidence to `document_claims`/`claim_evidence`, and record rejected-item
warnings/counts in `runs.manifest["claim_extraction"]`. Limits
(`--max-claims-per-document`, `--claim-max-batches-per-document`), profile
version, prompt/schema version, and paper content hash form the
`claim_extraction_cache` key; cache hits make no LLM calls. Disabled runs
record an explicit `enabled: false` stage manifest and keep default config
fingerprints unchanged.

### 5. Stage 3 — Bridge Scoring

Builds A/C topic and paper-entity graphs. Candidate bridge entities are scored
using frequency, background-aware PMI, specificity penalty, and graph
centrality. Candidates are filtered and ranked deterministically; top-K bridges
are stored in `run_bridges` with supporting PMIDs, and novelty flags are derived
from Stage 1 disjointness. A bounded universal graph (`core/universal_graph.py`)
is also built from run-corpus co-mentions and stored claims, deterministic
communities are detected (`core/communities.py`), and bounded evidence-scored
bridge paths between A/C anchors (`core/bridge_paths.py`) are persisted to
`bridge_paths` and summarized in `runs.manifest["bridge_scoring"]["bridge_paths"]`.

### 6. Stage 4 — Grounded Synthesis

Selects supporting evidence per side for the top bridge and asks the LLM for a
typed hypothesis, causal chain, mechanisms, PMIDs, confidence, and quotes.
Programmatic verification checks structure, corpus/side membership, bridge
mentions, and quote grounding, with a repair loop when needed. An independent
critic pass runs afterward and its references are verified. The hypothesis and
synthesis/critic/verification provenance are persisted.

### 7. Stage 5 — Scoring, Protocol, and Dossier

Computes deterministic confidence and novelty scores using the active domain
profile's configurable weights, critic penalties, and rubric versions.
Generates a typed validation plan from the domain profile's validation
template and verifies linked chain steps, protocol items, and PMIDs. Builds a
citation traceability table mapping every emitted PMID to where it was used and
creates a validated `dossier-v1` containing hypothesis, bridge network, scores,
protocol, citations, provenance, and warnings. Writes `dossier.json` and
`dossier.md` under `SYNAPSE_REPORT_DIR/<run_id>/`, then updates the hypothesis
row in place with final scores, novelty status, protocol, and dossier. Dossier
provenance records the domain profile, concept/claim schema versions, models,
prompt versions, and rubrics.

### 8. Domain Profiles

Biomedical assumptions are isolated in the default `biomedical` domain profile:
concept types/defaults, claim relations (including semantic polarity and
direction) and chain roles, validation-template prompt text and sections,
scoring weights/rubric versions, and allowed document/citation sources.
`engineering` is the second profile and the default for local corpus mode,
adding technical concept types, relations, validation sections, and engineering
rubric versions. Scoring profiles declare normalization specs (support/citation
caps, mechanistic sub-weights, critic verdict scores, novelty absence scales)
and novelty thresholds; validation templates declare required/optional sections
with `min_items` and `requires_evidence` rules. Profiles can be loaded from
JSON/TOML files and deep-merged with nested overrides through
`synapse.domains.registry`; `RunConfig` records file/override provenance in its
fingerprint and snapshot. The pipeline core consumes domain-neutral profile,
document, section, chunk, validation-template, and scoring models; additional
profiles can be registered without changing pipeline orchestration. Existing
biomedical config fingerprints remain stable, while non-default profiles and
overrides are included in fingerprints and run manifests.

### 9. Dashboard and cancellation

`app/dashboard.py` imports only Streamlit and `synapse.services`.
`DashboardService` owns all database reads, dossier validation, config
construction, and pipeline launching. Viewing existing dossiers requires no
API keys or network. The **Provenance** tab exposes scoring/validation
provenance and universal-graph/bridge-path summaries; the **Corpus** tab
exposes local report provenance, graph metrics, communities, bridge paths,
patterns, structured plans, and advanced profile file/override inputs. The
**Citation Map** tab reads stored `papers`,
`run_papers`, `citation_edges`, `run_bridges`, `bridge_paths`, and `entities` through
`DashboardService.get_citation_map()`; `core/citation_map.py` assembles a
deterministic timeline graph (publication year x-axis, cluster lanes, in-run
citation counts, optional author/bridge overlays, and metadata fallback for
graph-only PMIDs) rendered with Streamlit's bundled Vega-Lite chart.

New runs execute as background jobs; the UI polls detailed progress built from
runner events and persisted manifests: a live six-stage stepper, progress bar,
elapsed time, per-stage timings/summaries/details, LLM calls/cost, warnings, and
a timestamped event log. The pipeline runner also emits structured progress
events (`run_created`, `stage_started`, `stage_completed`, failures,
cancellations, and completion). A **Stop pipeline** action requests cooperative
cancellation at the next safe checkpoint; the run becomes `cancelled` and
completed stages are preserved for resume. Dashboard startup configures Rich
logging so pipeline stage/error logs also appear in the server terminal.

### 10. Evaluation

`synapse eval` runs golden Swanson cases through `PipelineRunner`, collects
metrics such as recovery@k, concept recall, citation validity, novelty false
positives, and cost, then writes `evaluation_report.json` and
`evaluation_report.md`. `synapse eval --patterns` runs optional offline local
pattern-detector benchmark cases for contradictions, gaps, and cross-domain
transfers, writing `pattern_evaluation_report.json` and
`pattern_evaluation_report.md` with recall, precision, evidence coverage, and
per-case matched/missing/unexpected patterns.

### 11. Local corpus mode

`synapse corpus` and the dashboard **Corpus** tab bypass the PubMed stages
entirely. `LocalCorpusService` owns upload validation/deduplication, the
`ingestion_jobs` queue, parser/OCR execution, paper/document/reference
persistence, bounded engineering-profile concept/claim extraction, universal
graph communities and bounded bridge paths, relation-polarity-aware pattern
detectors (contradictions, gaps, cross-domain transfers), local graph and BM25
retrieval, verified synthesis with optional generic structured validation
plans, and `local_runs` report artifacts under
`SYNAPSE_REPORT_DIR/local/<run_id>/`. New tables (`ingestion_jobs`,
`document_references`, `document_concepts`, `document_claims`, `local_runs`)
are created by migration `0006`; span evidence and claim metadata by migration
`0009`, and the per-paper `claim_extraction_cache` by migration `0010`. Local LLM calls log to `llm_calls` with
`run_id=NULL` so they remain separate from biomedical runs while preserving
prompt/model provenance. Migration `0014` adds nullable audit bundle metadata
columns to `runs` and `local_runs`; local report and pipeline dossier schemas
are unchanged. Local run detail also exposes the shared evidence trail for
structured plans, patterns, bridges, paths, claims, and document/chunk quotes.
