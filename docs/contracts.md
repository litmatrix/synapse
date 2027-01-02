# Machine-Readable CLI Contracts

Synapse exposes opt-in machine-readable stdout via `--json` on CLI commands.
Default human output, exit codes, existing `--json-out` artifact copies, and
persisted artifacts (`dossier-v1`, `local-discovery-v1`, `audit-bundle-v1`,
`eval-v1`, `pattern-eval-v1`) are unchanged.

## Envelope

Every `--json` invocation emits exactly one JSON document to stdout:

```json
{
  "schema_version": "cli-json-v1",
  "command": "run",
  "ok": true,
  "data": {
    "schema_version": "run-summary-v1"
  },
  "error": null
}
```

Failed commands:

```json
{
  "schema_version": "cli-json-v1",
  "command": "diff",
  "ok": false,
  "data": null,
  "error": {
    "code": "run_not_found",
    "message": "run not found: missing-run",
    "details": {
      "local": false
    }
  }
}
```

Invariants:

- `ok == (exit_code == 0)`.
- `ok=true` requires `data` and `error=null`.
- `ok=false` requires `error`; `data` may still be present for domain results
  such as a failed audit verification or evaluation report.
- When `--json` is set, stdout contains only the JSON document; human output
  and Rich formatting are suppressed.
- `synapse config` remains unchanged as a legacy raw-settings JSON output.

## Versioned payload schemas

| Payload schema | Used by |
|---|---|
| `cli-json-v1` | Outer envelope on every `--json` command |
| `run-summary-v1` | `synapse run --json` |
| `ingestion-jobs-v1` | `synapse corpus add/process --json` |
| `corpus-list-v1` | `synapse corpus list --json` |
| `local-run-v1` | `synapse corpus run --json` (nested report is `local-discovery-v1`) |
| `audit-export-v1` | `synapse audit export --json` |
| `audit-verification-v1` | `synapse audit verify/verify-bundle --json` |
| `diff-v1` | `synapse diff --json` |
| `eval-v1` | `synapse eval --json` |
| `pattern-eval-v1` | `synapse eval --patterns --json` |
| `collection-list-v1` | `synapse collections list --json` |
| `collection-detail-v1` | `synapse collections show --json` |
| `saved-paper-list-v1` | `synapse collections saved --json` |
| `tag-list-v1` | `synapse collections tags --json` |
| `note-list-v1` | `synapse collections notes --json` |
| `library-mutation-v1` | `synapse collections create/update/archive/unarchive/delete/save-paper/unsave-paper/add-paper/remove-paper/create-tag/tag-paper/untag-paper/tag-collection/untag-collection/delete-tag/note/update-note/delete-note/link-run/unlink-run --json` |
| `export-result-v1` | `synapse export workspace|library|run --json` |
| `import-result-v1` | `synapse import [--dry-run] --json` |
| `deletion-dry-run-v1` | `synapse delete ... --dry-run --json` and `collections delete --hard --dry-run --json` |
| `deletion-audit-v1` | `synapse delete ... --confirm-token ... --json` and `collections delete --hard --confirm-token ... --json` |
| `backup-manifest-v1` | Companion `<backup>.manifest.json` schema and nested in backup results |
| `backup-result-v1` | `synapse backup create --json` |
| `backup-verification-v1` | `synapse backup verify --json` |
| `restore-result-v1` | `synapse backup restore --json` |
| `agent-tool-catalog-v1` | `synapse mcp tools --json` and `GET /v1/tools` |
| `agent-result-v1` | MCP `tools/call` structured content and HTTP `POST /v1/tools/<tool>` success envelopes |
| `agent-error-v1` | HTTP agent API failure envelopes (with stable `error.code`) |
| `claim-list-v1` | `synapse claims list --json` |
| `claim-detail-v1` | `synapse claims show --json` |
| `claim-mutation-v1` | `synapse claims create/status/note/link-* --json` |
| `claim-history-v1` | `synapse claims history --json` |
| `claim-sync-v1` | `synapse claims sync --json` |
| `claim-reconcile-v1` | `synapse claims reconcile --json` |
| `alert-baseline-v1` | `synapse alerts baseline create/create-query/list --json` |
| `alert-comparison-v1` | `synapse alerts compare --json` and `synapse audit diff --baseline-id ... --json` |
| `alert-record-v1` | `synapse alerts show --json` |
| `alert-list-v1` | `synapse alerts list --json` |
| `alert-mutation-v1` | `synapse alerts ack/dismiss --json` |
| `library-import-v1` | `synapse library import --json` |
| `library-export-v1` | `synapse library export --json` |
| `library-import-job-v1` | `synapse library show-import --json` |
| `library-import-list-v1` | `synapse library imports --json` |
| `study-metadata-v1` | `synapse study-metadata show --json` |
| `study-metadata-list-v1` | `synapse study-metadata list --json` |
| `study-metadata-extraction-v1` | `synapse study-metadata extract --json` and `synapse corpus extract-metadata --json` |
| `evidence-quality-v1` | `synapse calibration quality --json` |
| `conflict-severity-v1` | `synapse calibration conflicts --json` |
| `falsification-summary-v1` | `synapse calibration falsification --json` |
| `evidence-calibration-v1` | `synapse calibration show --json` |
| `evidence-trail-v1` | Public service/dashboard evidence trail contract (`EvidenceTrailView`) |
| `ontology-resolution-v1` | `synapse ontology map --json` |
| `ontology-mapping-v1` | Ontology mapping record view contract (`OntologyMappingView`) |
| `ontology-mapping-list-v1` | `synapse ontology map-paper|map-run|mappings --json` |
| `ontology-catalog-v1` | `synapse ontology list --json` |
| `ontology-validation-v1` | `synapse ontology validate --json` |

`note-list-v1` and library/collection note views accept the additive
`ledger_claim` note target kind for reviewer notes on claim ledger entries.
`run-summary-v1` and `local-run-v1` include an optional `collection_scope`
(`collection-scope-v1`) object for opt-in collection/project scoped runs; it is
`null`/absent for default full-corpus runs, preserving existing payload
validity. Persisted pipeline manifests include a `collection_scope` block only
for scoped runs.

Schema snapshots and golden payloads live under
`tests/fixtures/contracts/v1/`.

## Stable error codes

`error.code` values are stable machine identifiers; `error.message` is
human-readable and may change. New codes may be added; existing codes are not
renamed or reused.

| Code | Meaning |
|---|---|
| `alert_baseline_not_found` | Alert baseline id was not found. |
| `alert_compare_failed` | Alert snapshot comparison failed or evidence provenance was invalid. |
| `alert_config_incompatible` | Baseline and new snapshot config/provenance are incompatible. |
| `alert_not_found` | Alert id or alert key was not found. |
| `alert_scope_invalid` | Alert baseline/compare scope or arguments are invalid. |
| `audit_bundle_failed` | Audit bundle export or generation failed. |
| `audit_failed` | Agent audit log could not be persisted for a mutation. |
| `audit_verification_failed` | Audit bundle verification reported failed checks. |
| `auth_required` | Local agent API bearer token is missing or not configured. |
| `backup_checksum_mismatch` | Backup file size or SHA-256 checksum did not match. |
| `calibration_failed` | Evidence calibration, conflict severity, or falsification generation failed. |
| `calibration_not_found` | Calibration assessment or its subject was not found. |
| `backup_invalid` | Backup is missing, corrupt, or failed validation. |
| `backup_schema_too_new` | Backup schema revision is newer than this Synapse version supports. |
| `backup_unsupported_database` | Backup/restore only supports file-backed SQLite databases. |
| `claim_conflict` | A canonical claim already exists in the collection. |
| `claim_evidence_missing` | Claim evidence span or source document claim was not found. |
| `claim_link_conflict` | Claim target link is invalid or conflicts with an existing role. |
| `claim_not_found` | Claim ledger id was not found. |
| `collection_archived` | Collection is archived and read-only for ledger mutations. |
| `collection_not_found` | Collection id was not found. |
| `confirmation_required` | A dry-run confirmation token is required for this hard delete. |
| `delete_target_not_found` | Deletion target id was not found. |
| `diff_failed` | Run/report diff could not be built. |
| `document_not_found` | Local document was not found. |
| `dossier_invalid` | Stored pipeline dossier is missing or invalid. |
| `evaluation_failed` | Evaluation completed with failed cases. |
| `export_checksum_mismatch` | Export archive file or manifest payload checksum did not match. |
| `export_invalid` | Export/import archive is malformed or fails validation. |
| `export_schema_unsupported` | Export schema version or database revision is unsupported. |
| `import_conflict` | Import conflicts with existing records or destinations. |
| `library_export_failed` | Library export failed while writing the requested format. |
| `library_import_failed` | Library import failed while parsing or persisting entries. |
| `ingestion_failed` | Document ingestion/parsing failed. |
| `ingestion_job_not_found` | Ingestion queue job was not found. |
| `insufficient_scope` | Agent token does not have the required tool scope. |
| `invalid_argument` | Command arguments or values are invalid. |
| `invalid_audit_bundle` | Audit bundle is missing, malformed, or inconsistent. |
| `invalid_library_file` | Library import file or sidecar is missing, malformed, or invalid. |
| `invalid_confirmation_token` | Deletion confirmation token is malformed or does not match. |
| `invalid_cursor` | Agent pagination cursor is malformed or does not match the query. |
| `invalid_json` | Input JSON could not be parsed. |
| `invalid_snapshot_section` | Diff snapshot section is malformed. |
| `invalid_status_transition` | Claim status transition is not allowed or lacks required evidence/reason. |
| `invalid_token` | Agent bearer token is invalid. |
| `invalid_tool_input` | Agent tool input failed strict validation. |
| `local_corpus_error` | Local corpus command failed. |
| `local_discovery_failed` | Local corpus discovery failed. |
| `not_found` | Requested resource was not found. |
| `note_not_found` | Note id was not found. |
| `ontology_mapping_failed` | Ontology normalization or mapping failed. |
| `ontology_mapping_invalid` | Ontology mapping specification or file is invalid. |
| `ontology_profile_incompatible` | Domain profile is missing or incompatible for ontology mapping. |
| `ontology_term_not_found` | Ontology term or canonical id was not found. |
| `orphan_rows_detected` | Post-deletion foreign key or orphan consistency check failed. |
| `paper_not_found` | Paper id was not found. |
| `pattern_evaluation_failed` | Pattern benchmark completed with missing or unexpected patterns. |
| `pdf_folder_invalid` | PDF import folder is missing, empty, or contains no supported files. |
| `pipeline_cancelled` | Pipeline was cancelled. |
| `pipeline_failed` | Pipeline failed during stage execution. |
| `profile_not_found` | Domain profile was not found. |
| `profile_override_invalid` | Domain profile override JSON or merge was invalid. |
| `rate_limit_exceeded` | Agent API rate limit exceeded; retry after the indicated delay. |
| `report_invalid` | Stored local discovery report is missing or invalid. |
| `request_too_large` | Agent HTTP request body exceeds the configured size limit. |
| `response_too_large` | Agent tool result exceeds the configured response size limit. |
| `restore_failed` | Restore validation or migration failed without replacing the target. |
| `restore_target_exists` | Restore target exists and explicit replace was not requested. |
| `run_budget_required` | A run tool requires explicit LLM call and cost budgets. |
| `run_kind_mismatch` | Diff operands have different run kinds. |
| `run_not_found` | Pipeline or local run id was not found. |
| `saved_paper_not_found` | Saved paper id was not found. |
| `stale_dry_run` | Deletion state changed since dry-run; prepare a fresh manifest. |
| `study_metadata_extraction_failed` | Study metadata extraction failed. |
| `study_metadata_not_found` | Study metadata or its paper was not found. |
| `subject_not_completed` | Run is not completed. |
| `tag_not_found` | Tag id or name was not found. |
| `tool_execution_failed` | Agent tool handler failed unexpectedly. |
| `tool_not_found` | Requested agent tool name was not found. |
| `unexpected_error` | Unexpected command failure. |
| `unsupported_library_format` | Library import/export format is not supported. |
| `validation_error` | Input failed validation. |

Exit codes remain: `0` success, `1` domain/verification/runtime failure, and
`2` for Typer/Click CLI syntax errors (which may occur before `--json` can be
processed).

## Local Agent API contracts

MCP stdio and the optional local HTTP API expose the same strict, versioned
tool catalog (`agent-tool-catalog-v1`). Every tool input model rejects unknown
fields, every list tool has a bounded `limit` and opaque cursor, and response
envelopes are capped by `max_response_bytes` with explicit truncation metadata.

- MCP `tools/call` returns an `agent-result-v1` object as JSON text and
  `structuredContent`; tool failures use `isError: true` with a stable
  `error.code` rather than crashing the JSON-RPC session.
- HTTP `POST /v1/tools/<tool>` returns `agent-result-v1` on success and
  `agent-error-v1` on failure with matching HTTP status (`401` auth, `403`
  scope, `429` rate limit + `Retry-After`, `413` body size limit, `400`
  validation/cursor errors, `404` unknown tool).
- Only `GET /healthz` is unauthenticated; `/openapi.json` and `/v1/tools`
  require the configured bearer token.
- Rate limiting is per token, audit metadata never stores raw tokens,
  arguments, results, prompts, or secrets, and destructive tools are not part
  of the v1 catalog.

## Versioning and deprecation

- Schema versions use `<domain>-vN`, for example `run-summary-v1`.
- Within a schema version, the JSON shape is frozen: any field addition,
  removal, rename, type/nullability change, or semantic change requires a new
  `-v2` schema.
- CLI emits the latest supported schema version by default. Old schema models
  and golden fixtures are retained for at least one minor release when a new
  version is introduced.
- Deprecations are documented in the README/changelog. Consumers should reject
  unknown `schema_version` values.
- Error codes are additive within a major contract; removed codes are reserved
  during the deprecation window.
