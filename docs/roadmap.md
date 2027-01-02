# Synapse Roadmap — P0 to P3

## Positioning

Synapse should not compete as a generic “AI that reads papers and suggests
hypotheses.” That capability is becoming a commodity.

Synapse should become the **reproducible, auditable discovery and evidence-audit
engine** for researchers and AI agents:

> Given public literature and private documents, Synapse produces graph-backed,
> verifiable, replayable hypotheses, contradictions, gaps, transfer
> opportunities, and falsifiable validation plans — with every claim traceable
> to its source.

The defensible advantage is the combination of:

1. deterministic graph/scoring/search algorithms,
2. LLMs used only for language understanding and synthesis,
3. strict source-span verification,
4. domain-configurable schemas, scoring, and validation templates,
5. private/local corpora and local-first deployment,
6. longitudinal project memory and review workflows,
7. audit-ready reproducibility artifacts,
8. an agent-ready engine API/MCP interface.

## Priority definitions

- **P0 — Trustworthy foundation.** Make current discovery outputs inspectable,
  reproducible, diffable, and contract-tested. Ship before expanding the
  product surface.
- **P1 — Agent-ready and longitudinal workflow.** Expose Synapse as
  infrastructure for agents and turn research projects into living evidence
  workspaces.
- **P2 — Scientific evidence quality and domain moats.** Add study-quality
  signals, conflict calibration, ontology mapping, domain packs, and
  incremental large-corpus workflows. These are harder for generic agents and
  search tools to copy.
- **P3 — Ecosystem, collaboration, and scale.** Add integrations, multi-user
  collaboration, hosted/self-hosted API operation, public benchmarks, and
  enterprise deployment features.

## Current baseline

Already implemented and reusable:

- resumable/cached six-stage biomedical pipeline with config fingerprints,
- evidence-span verification and optional claim extraction,
- cached embeddings and hybrid retrieval,
- universal graph, deterministic communities, bounded bridge paths,
- relation-polarity pattern detectors: contradictions, gaps, cross-domain transfers,
- configurable domain profiles, scoring specs/thresholds, validation templates,
- generic structured-plan verification and local structured plans,
- local corpus ingestion, OCR, graphs, reports, and pattern benchmarks,
- local library: collections/projects/reading lists, saved papers, tags, notes,
  run links, CLI, and dashboard Library tab,
- safe data ownership: versioned redacted workspace/library/run export/import,
  state-bound deletion dry-run manifests, and validated SQLite backup/restore,
- local agent API: strict bounded MCP stdio tool server, optional loopback HTTP
  API/OpenAPI 3.1 schema, bearer auth/scopes, rate limits, and audit metadata,
- collection-scoped discovery runs: opt-in collection/project corpus snapshots,
  fingerprint/corpus-hash provenance, automatic run links, and dashboard/CLI
  scope controls,
- longitudinal claim ledger: canonical project claims, stance-aware evidence/
  target links, review notes, hash-chained status history, sync/reconcile, CLI
  and dashboard review controls,
- new-evidence alerts and delta updates: deterministic collection/query
  baselines, supporting/opposing/contradiction/gap/transfer/source deltas,
  provenance-rich alert feed/review lifecycle, CLI/`audit diff`, and dashboard
  Alerts tab,
- library import/export connectors: BibTeX/RIS/Zotero parsers/writers,
  DOI/PMID/content-hash dedupe with conflict reporting, PDF-folder ingestion,
  idempotent import provenance and collection/member/tag/note roundtrip,
- study design/quality metadata: grounded span-verified study type/population/
  intervention/sample/endpoints/limitations/publication fields, deterministic
  profile pattern fallback and conflict/unknown states, opt-in LLM extraction,
  evidence-view and optional scoring integration,
- evidence calibration and conflict severity: profile-driven quality weighting
  (study metadata/source/recency/retractions/citation context), deterministic
  conflict severity/disagreement summaries, optional calibrated confidence
  component, falsification-aware summaries, CLI/dashboard views,
- ontology normalization and mapping: profile-configurable MeSH/ChEBI/HPO/UMLS/
  custom alias resolution with confidence, ambiguity handling, manual overrides,
  deprecated/archived/removed term policies, persisted canonical-ID mapping
  provenance without mutating source spans, CLI/dashboard views,
- offline benchmark/evaluation harness and dashboard AppTest coverage.

## Roadmap summary

| ID | Priority | Feature | Primary deliverables | Primary tests |
|---|---|---|---|---|
| P0.1 | P0 | Canonical audit bundle and verifier | Replayable bundle + checksum verifier + CLI | Golden-hash, tamper, migration/regression |
| P0.2 | P0 | Evidence trail API and drill-down UI | Claim→quote→document→graph traceability views | Service, dashboard AppTest, contract |
| P0.3 | P0 | Run/report diff and reproducibility checks | Deterministic diff of configs, scores, evidence, patterns, plans | Golden fixtures, fingerprint invariance |
| P0.4 | P0 | Stable machine-readable output contracts | Versioned JSON schemas + CLI `--json` + compatibility tests | Schema/golden snapshot, CLI |
| P0.5 | P0 | Safe export, backup, and deletion audit | Workspace/library/run export, delete dry-run manifest, restore validation | Roundtrip, cascade, security/migration |
| P1.1 | P1 | MCP server / local agent API | Bounded read/write tools, auth/scopes, OpenAPI/MCP schemas | Contract, auth, rate-limit, fake-provider |
| P1.2 | P1 | Collection-scoped discovery runs | Opt-in corpus scope from collections/projects; fingerprint/provenance | Opt-in compatibility, graph/report, dashboard |
| P1.3 | P1 | Longitudinal claim ledger and statuses | Claim records/statuses linked to projects, notes, runs, evidence | State transitions, cascade, service/CLI |
| P1.4 | P1 | New-evidence alerts and delta updates | Snapshot diffing for support/contradiction/gap-fill/transfer changes | Deterministic fixture deltas, alert tests |
| P1.5 | P1 | Library import/export connectors | BibTeX/RIS/Zotero export/import, PDF folders, idempotent dedupe | Parser fixtures, dedupe, roundtrip |
| P2.1 | P2 | Study quality and design metadata | Study type/context/sample/limitations extraction with evidence spans | Fixture extraction, verification, fallback |
| P2.2 | P2 | Evidence calibration and conflict severity | Quality-weighted confidence, disagreement summaries, falsification signals | Deterministic score tests, profile overrides |
| P2.3 | P2 | Ontology normalization and mapping | Profile-configurable MeSH/ChEBI/HPO/custom alias resolution + confidence | Mapping fixtures, ambiguity handling |
| P2.4 | P2 | Domain pack SDK and registry | Versioned domain packs, validation, import/export, compatibility checks | Load/override/version/contract tests |
| P2.5 | P2 | Incremental large-corpus ingestion | Delta ingestion, incremental extraction/embeddings, budgeted updates | Delta/cost/idempotency tests |
| P3.1 | P3 | Hosted/self-hosted API and SDK | OpenAPI/SDK, workspace auth, pagination, background jobs, rate limits | API/integration/security tests |
| P3.2 | P3 | Multi-user workspaces and review workflow | Workspaces, roles/permissions, sharing, comments/approvals, audit log | Authorization, migration, isolation tests |
| P3.3 | P3 | Research ecosystem integrations | ELN/LIMS, reference managers, experiment tracking, webhooks | Connector contract/mock tests |
| P3.4 | P3 | Public benchmark suite and certification | Expert-labeled discovery/audit benchmarks, reproducibility badges | Eval/regression/contamination checks |
| P3.5 | P3 | Enterprise deployment and operations | Postgres scale, object storage, backups/retention, observability, on-prem package | Ops/load/backup/restore/security tests |

---

## P0 — Trustworthy, inspectable, reproducible foundation

### P0.1 Canonical audit bundle and verifier

**Goal:** Every completed pipeline run and local discovery report can be
exported as a canonical, checksummed audit bundle that a third party can
inspect and verify without trusting the LLM.

**Scope:**
- Add a canonical `audit_bundle` artifact containing:
  - package/pipeline/profile versions and resolved config fingerprint,
  - source corpus identifiers/hashes and retrieval constraints,
  - prompt/model/rubric/validation-template/scoring-profile hashes,
  - artifact hashes for dossier/local report JSON and Markdown,
  - graph/community/path/pattern/claim/evidence summaries,
  - deterministic input and output checksums.
- Add a verifier that checks artifact hashes, schema versions, profile/config
  consistency, required provenance fields, and evidence-span integrity.
- Add CLI (`synapse audit verify ...` / export option) and service API.
- Keep default pipeline fingerprints, cached runs, and existing artifacts
  unchanged unless audit export is requested.

**Tests / acceptance:**
- Golden checksum tests for fixed fixture runs; verify stable hashes across
  repeated runs and volatile-field exclusion.
- Tamper tests: mutate a quote, score, manifest field, or profile version and
  confirm verification fails with a specific error code.
- Backward-compatibility tests for existing run/local reports without bundles.
- Migration/regression tests ensure no schema or fingerprint drift.

### P0.2 Evidence trail API and drill-down UI

**Goal:** Let researchers move from a hypothesis, bridge, path, or pattern
back to the exact supporting and opposing evidence.

**Scope:**
- Add service/view models for evidence chains:
  - hypothesis step → chain evidence → corpus paper,
  - bridge/path → claims/edges → PMIDs/documents → chunk/quote,
  - pattern → opposing/context evidence records,
  - local hypothesis → structured plan item → document/chunk quote.
- Add bounded query APIs and dashboard drill-down sections/expanders.
- Show contradiction/opposition polarity, document titles, and quote locations.
- Preserve strict quote grounding and allow explicit “unverified/missing”
  states rather than hiding gaps.

**Tests / acceptance:**
- Service tests resolve every evidence link to stored quotes and reject
  dangling references.
- Dashboard AppTest covers path/bridge/pattern/structured-plan drill-down.
- Large-chain queries obey result/character bounds and remain deterministic.

### P0.3 Run and report diffing / reproducibility checks

**Goal:** Make changes between runs or local corpora understandable.

**Scope:**
- Add deterministic diff models for:
  - config/profile/scoring/validation changes,
  - corpus membership and source hash changes,
  - top bridges, scores, paths, communities, patterns, hypotheses,
  - artifact checksum changes.
- CLI/dashboard view: run-vs-run and local-run-vs-local-run diff with explicit
  “config changed / evidence changed / model output changed” separation.
- Reuse config fingerprints; explicitly flag when differences are expected
  because scientific config changed.

**Tests / acceptance:**
- Golden fixture diffs with known deltas; identical-run diff is empty.
- Changing a profile override/score threshold changes only expected diff fields.
- Cached resume does not produce spurious diffs.

### P0.4 Stable machine-readable contracts

**Goal:** Make CLI/service outputs safe for scripts, agents, and integrations.

**Scope:**
- Versioned JSON output schemas for run summaries, audit verification,
  library/collection views, evidence chains, diffs, and pattern reports.
- Add `--json` output modes where practical without breaking existing human
  output.
- Contract fixtures stored under tests; schema versioning and deprecation rules.
- Document stable error codes (e.g., `run_not_found`, `invalid_audit_bundle`,
  `profile_override_invalid`).

**Tests / acceptance:**
- Golden contract tests validate JSON against schema and semantic invariants.
- CLI tests cover `--json` output and exit codes.
- Existing commands/output tests remain backward compatible.

### P0.5 Safe export, backup, and deletion audit

**Goal:** Make local-first data ownership and destructive operations safe.

**Scope:**
- Workspace export/import for library collections, saved papers, tags, notes,
  run links, and optionally run/report metadata.
- Deletion dry-run report showing counts of dependent rows/notes/links before
  hard delete; explicit confirmation tokens/options for hard deletes.
- SQLite backup/restore helper with integrity checks and migration compatibility.
- Redaction rules for exports (no API keys, no raw LLM secrets; configurable
  raw-cache inclusion).

**Tests / acceptance:**
- Export → import roundtrip preserves IDs/links/timestamps per contract.
- Dry-run matches actual cascade effects; hard-delete tests verify no orphan
  rows when foreign keys are enabled.
- Backup/restore tests verify schema version and checksums.

**Status:** Implemented in `services/export.py`, `services/deletion.py`,
`services/backup.py`, CLI `export`/`import`/`delete`/`backup` (plus audited
`collections delete --hard`), and dashboard Library danger-zone preview; see
`tests/services/test_export_service.py`, `test_deletion_service.py`,
`test_backup_service.py`, and `tests/test_safe_data_cli.py`.

---

## P1 — Agent-ready engine and living research workspace

### P1.1 MCP server / local agent API

**Goal:** Make Synapse the evidence engine agents call rather than a
competitor to chat agents.

**Scope:**
- Expose bounded tools/endpoints:
  - search/retrieve papers and local documents,
  - get/verify claims and evidence spans,
  - query runs/reports/hypotheses,
  - find contradictions, gaps, cross-domain transfers,
  - find bridge paths/communities,
  - create/query collections, saved papers, notes, run links,
  - generate/verify structured validation plans.
- Tool schemas with strict input/output models, result caps, cursor pagination,
  explicit read vs write scopes, local auth token, and audit logs.
- MCP server + optional local HTTP API; no background LLM calls without an
  explicit request/budget parameter.
- Versioned tool schemas and clear error codes.

**Tests / acceptance:**
- Contract tests for every tool schema, bounding, pagination, invalid inputs,
  and error codes.
- Security tests: path traversal blocked, SQL/shell injection impossible,
  write scope/auth enforced, no secrets in logs/responses.
- Fake-client integration tests covering a full research loop through the API.

**Status:** Implemented in `src/synapse/agent/` (strict tool catalog, bounded
read/write/run handlers, bearer auth/scopes, per-token rate limiting, redacted
audit events migration `0015`, MCP stdio server, optional stdlib loopback HTTP
API/OpenAPI 3.1), CLI `synapse mcp tools|serve` and
`synapse api schema|serve`, with offline contract/security/tool/MCP/CLI tests in
`tests/agent/`. Destructive delete/import/backup/export tools are intentionally
out of scope for the v1 agent catalog.

### P1.2 Collection-scoped discovery runs

**Goal:** Let collections/projects act as an explicit corpus scope for new
work without changing existing default behavior.

**Scope:**
- Add opt-in `collection_id`/`project_id` corpus scope to pipeline retrieval
  and local discovery, plus explicit behavior for included saved papers and
  uploaded documents.
- Include collection membership/config in the fingerprint only when opt-in is
  used; preserve existing default fingerprints.
- Record scope provenance in manifests/reports and link produced runs back to
  the collection automatically (idempotent).
- Dashboard/CLI controls with clear scope indicator.

**Tests / acceptance:**
- Opt-in run uses expected paper/document IDs; changing collection membership
  changes fingerprint/corpus hash.
- Default runs remain byte-for-byte fingerprint-compatible.
- Reports/manifests/dashboard show scope source and linked collection.

**Status:** Implemented in `core/corpus_scope.py`,
`services/collection_scope.py`, pipeline config/retrieval/runner/dossier,
local corpus service/report/audit with migration `0016`, CLI
`run`/`corpus run` scope flags, and dashboard Run New/Corpus selectors. Tests
cover default fingerprint compatibility, membership-sensitive hashes,
pipeline/local filtering, provenance, automatic links, legacy report
compatibility, and CLI/dashboard controls in
`tests/pipeline/test_collection_scope_pipeline.py`,
`tests/services/test_local_corpus_scope.py`,
`tests/test_collection_scope_cli.py`, and dashboard AppTests.

### P1.3 Longitudinal claim ledger and review statuses

**Goal:** Turn project/library data into a persistent scientific memory.

**Scope:**
- Add a project/collection-scoped claim ledger:
  - canonical claim identity, normalized entities/relations,
  - statuses: `proposed`, `supported`, `contested`, `validated`,
    `rejected`, `stale`,
  - links to supporting/opposing evidence, notes, saved papers, runs,
    hypotheses, and patterns,
  - reviewer notes and simple review events/audit history.
- Service/CLI/dashboard views for claim status changes and evidence counts.
- Explicit provenance for status transitions; deterministic timestamps/audit
  records.

**Tests / acceptance:**
- Status transition matrix and invalid-transition tests.
- Link/cascade tests when papers/runs/collections are removed/archived.
- Dashboard/CLI tests for creating, filtering, and reviewing claims.
- Existing library/corpus behavior remains unchanged.

**Status:** Implemented in `services/claim_ledger.py`, migration `0017`, note
target extension, export/deletion integration, CLI `synapse claims ...`, and
dashboard **Claims** tab. Tests cover canonical identity, full transition
matrix, required reasons/evidence validation, hash-chain verification, link
idempotency/conflicts, paper/run/local-run/collection cascades, archive
read-only behavior, sync/reconcile, export/import roundtrip, CLI JSON
contracts, and dashboard review flows.

### P1.4 New-evidence alerts and delta updates

**Goal:** Alert researchers when new literature or documents change prior
conclusions.

**Scope:**
- Store reproducible baseline snapshots for a collection/project or query.
- Compare new corpus/claims/patterns against baseline and classify deltas:
  - new supporting/opposing evidence,
  - new contradiction,
  - resolved or filled gap,
  - new transfer candidate,
  - retracted/changed source document.
- Deterministic alert records linked to project/collection; CLI `synapse audit
  diff`/alert feed; dashboard section.
- No automatic LLM spending unless bounded opt-in; offline deterministic mode
  works from fixtures.

**Tests / acceptance:**
- Fixture-based delta tests cover each alert type and negative/no-op cases.
- Repeated update with unchanged corpus produces no alerts.
- Alert provenance points to exact records/quotes; config/caches respected.

**Status:** Implemented in `core/alerts.py`, `services/alerts.py`, migration
`0018`, export/deletion integration, CLI `synapse alerts ...` /
`synapse audit diff --baseline-id`, and dashboard **Alerts** tab. Tests cover
baseline idempotency, volatile-field invariance, exact fixture deltas for all
alert kinds, query config incompatibility and refresh, provenance/hash
validation, lifecycle and archived guards, collection cascade/export roundtrip,
versioned CLI contracts/error codes, and dashboard capture/filter/review flows.

### P1.5 Library import/export connectors

**Goal:** Lower friction for importing existing researcher libraries.

**Scope:**
- BibTeX and RIS import/export; Zotero export/import compatible fields;
  PDF-folder ingestion mapped to existing local upload pipeline.
- DOI/PMID/content-hash deduplication and conflict reporting.
- Import into collections/tags/notes where present; idempotent repeated imports.
- Keep original metadata provenance and warning counts.

**Tests / acceptance:**
- Fixture parsers for malformed/partial entries, encodings, duplicate DOIs.
- Idempotency: importing the same library twice creates no duplicates.
- Export→import roundtrip preserves collection membership/tags/notes.

**Status:** Implemented in `core/library_formats.py`,
`services/library_connectors.py`, migration `0019`, export/deletion
integration, CLI `synapse library import/export/imports/show-import`, and
dashboard Library connector section. Tests cover BibTeX/RIS/Zotero fixtures
(malformed, encodings, duplicate DOIs), identifier/content-hash dedupe and
conflict policies, dry-run/idempotent repeats, BibTeX/RIS/Zotero roundtrip with
sidecar metadata, PDF-folder parsing/content-hash/DOI dedupe, archive/deletion
audit integration, CLI JSON contracts/error codes, and dashboard import/export
flows.

---

## P2 — Scientific evidence quality and domain moats

### P2.1 Study design and quality metadata

**Goal:** Improve confidence by modeling the quality and context of evidence,
not just quote presence.

**Scope:**
- Extract optional, span-grounded study metadata from papers/documents:
  study type, model/population, intervention/exposure, sample size, endpoints,
  limitations, publication type.
- Deterministic aggregation/validation with explicit unknown states.
- Add metadata to evidence views and scoring inputs; keep schema versioned and
  optional so existing runs remain valid.

**Tests / acceptance:**
- Grounded extraction fixtures; reject ungrounded metadata with warnings.
- Deterministic aggregation/conflict handling; confidence score changes are
  explainable and profile-configurable.
- Backward compatibility for papers without metadata.

**Status:** Implemented in `core/study_metadata.py`,
`services/study_metadata.py`, profile `StudyMetadataSpec`/fallback patterns,
migration `0020`, optional `StudyQualityScoringSpec` in confidence scoring,
evidence trail summaries, export/import integration, CLI
`study-metadata show/list/extract` / `corpus extract-metadata`, and dashboard
Corpus study-metadata panel. Tests cover grounded/invalid fixtures, explicit
unknown/conflict aggregation, deterministic pattern/metadata fallback, cache
idempotency, fake-LLM span verification/fallback, versioned scoring component,
archive roundtrip, CLI contracts/error codes, and dashboard extraction/display.

### P2.2 Evidence calibration and conflict severity

**Goal:** Move from simple polarity conflicts to calibrated evidence
assessment.

**Scope:**
- Score evidence quality/reliability and conflict severity using profile
  declarative specs; include study metadata, source type, recency,
  retractions/errata, and citation context when available.
- Add “what would change this conclusion” / falsification-aware summaries.
- Keep deterministic score breakdowns and explicit uncertainty.

**Tests / acceptance:**
- Golden score tests across quality profiles and conflict scenarios.
- Override/threshold tests; no hidden hard-coded weights.
- Provenance shows every input; unknown/missing data lowers confidence rather
  than being silently ignored.

**Status:** Implemented in `core/evidence_calibration.py`,
`services/calibration.py`, profile `EvidenceCalibrationSpec` /
`ConflictSeveritySpec` / `FalsificationSpec`, optional `evidence_calibration`
confidence component, migration `0021`, export integration, CLI
`calibration quality|conflicts|falsification|show`, and dashboard calibration
panels. Tests cover golden quality/severity/falsification scores, missing/unknown
penalties, retraction/erratum handling, profile weight/threshold overrides,
balanced/retracted/metadata-conflict scenarios, service caching/export/archive,
CLI contracts/errors, and dashboard panels.

### P2.3 Ontology normalization and mapping

**Goal:** Make cross-domain discovery robust across vocabularies.

**Scope:**
- Profile-configurable ontology mappings (e.g., MeSH, ChEBI, HPO, UMLS/custom)
  with alias resolution, confidence, ambiguity tracking, and manual overrides.
- Persist canonical IDs separately from surface forms; expose mapping provenance.
- Graph/claim normalization uses mappings without mutating source spans.

**Tests / acceptance:**
- Mapping fixture tests for synonyms, ambiguous terms, conflicts, and overrides.
- Archived/removed ontology terms handled deterministically.
- Graph/pattern outputs remain backward compatible for unmapped concepts.

**Status:** Implemented in `core/ontology.py`, `services/ontology.py`,
profile `OntologyMappingSpec` / alias / term / override specs with built-in
MeSH/ChEBI/HPO and custom catalogs, migration `0022`, export/deletion
integration, CLI `synapse ontology map|list|validate|map-paper|map-run|mappings`,
and dashboard Corpus ontology panel. Tests cover normalization/synonyms,
ambiguity margins/policies, manual override precedence, deprecated replacement
and archived/removed handling, validation errors, idempotent paper/run mapping,
archive roundtrip/cascade, backward compatibility, CLI contracts/errors, and
dashboard mapping display.

### P2.4 Domain pack SDK and registry

**Goal:** Make domain profiles a real ecosystem and customer moat.

**Scope:**
- Package validation templates, scoring specs, relation schemas, ontology
  mappings, prompts, and example fixtures into versioned domain packs.
- Pack validation, compatibility checks, import/export, and registry metadata.
- CLI/dashboard pack selection and provenance in manifests/audit bundles.

**Tests / acceptance:**
- Load/validate/override/roundtrip tests for built-in and custom packs.
- Invalid/unsafe packs rejected with actionable errors.
- Fingerprints/provenance reflect pack version/hash deterministically.

### P2.5 Incremental large-corpus ingestion and updates

**Goal:** Support realistic private libraries and long-running projects
without full recomputation.

**Scope:**
- Incremental document/paper delta ingestion with content/DOI/PMID hashing.
- Incremental concept/claim extraction and cached embeddings; bounded budgets.
- Stale extraction/mapping detection and re-processing policies.
- Convenience views for “what changed” and resume/retry behavior.

**Tests / acceptance:**
- Delta ingestion tests verify unchanged documents make zero provider calls.
- Content/model/profile changes invalidate only affected rows.
- Cost/latency bounds and deterministic ordering; failure/retry tests.

---

## P3 — Ecosystem, collaboration, and scale

### P3.1 Hosted/self-hosted API and SDK

- OpenAPI-compatible service layer, Python SDK, cursor pagination, job queues,
  webhooks, API keys/OAuth, rate limits, structured error envelopes.
- Read/write separation and audit logging; local/on-prem deployment packaging.
- Contract, load, authz, and security tests.

### P3.2 Multi-user workspaces and review workflows

- First-class workspaces/ownership for collections, saved papers, notes, runs,
  claim ledgers, and API tokens.
- Roles/permissions, sharing links, comments, review/approval states, and
  exportable audit logs.
- Migration path from single-workspace data; authorization/isolation matrix
  tests and dashboard AppTest coverage.

### P3.3 Research ecosystem integrations

- Reference managers (Zotero/Mendeley), ELN/LIMS, experiment tracking,
  ORCID/CRediT metadata, webhooks, browser/clipper integrations.
- Idempotent sync, conflict reports, and provenance preservation.
- Connector contract tests with mocked services; optional live smoke tests
  marked and excluded by default.

### P3.4 Public benchmark suite and certification

- Publish expert-labeled benchmarks for Swanson recovery, contradictions, gaps,
  transfers, evidence verification, and audit replay.
- Reproducibility badges/reports and contamination-resistant eval splits.
- CI regression thresholds, versioned benchmark data, and documentation of
  methodology and limitations.

### P3.5 Enterprise deployment and operations

- PostgreSQL scale tuning, object storage for artifacts/large corpora,
  background workers, observability/metrics/tracing, backup/retention policies,
  secrets management, on-prem packaging, and data-residency options.
- Operational runbooks, load tests, backup/restore tests, and security review.

---

## Cross-cutting definition of done

Every roadmap feature must satisfy:

1. **Evidence integrity:** any generated/cited statement remains traceable to
   verified source spans or explicitly marked unverified.
2. **Determinism:** deterministic ordering, IDs, hashes, and explainable score
   breakdowns; volatile fields excluded from reproducibility hashes.
3. **Backward compatibility:** existing default config fingerprints, cached
   runs, reports, and library data continue to validate; migrations are
   additive or include tested backfills/downgrades.
4. **Security/privacy:** no secrets in outputs/logs; safe path handling;
   bounded inputs; `uv run bandit -r src/` clean.
5. **Test gates:** unit/service/DB tests, migration metadata parity, dashboard
   AppTest where UI changes, CLI tests (human + JSON where applicable), and
   offline fixtures for external/LLM behavior.
6. **Documentation:** README/architecture/roadmap updated; CLI `--help` and
   report schemas reflect new behavior.
7. **Verification commands:**
   - `uv sync` when dependencies change
   - `uv run ruff format`
   - `uv run ruff check .`
   - `uv run mypy src`
   - `uv run pytest -v`
   - `uv run bandit -r src/`

## Explicit non-goals

- Generic chat/search assistant or PDF viewer competing with Zotero/Notion.
- Autonomous scientific claims without human-reviewable evidence and audit
  trails.
- LLM-generated prose as the source of truth.
- Implicitly feeding collections or private library items into retrieval
  without opt-in and provenance.
- Adding isolated features without a user-visible loop:
  **evidence → graph → hypothesis → validation → review → longitudinal memory**.
