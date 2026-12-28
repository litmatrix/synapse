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
| `evidence-trail-v1` | Public service/dashboard evidence trail contract (`EvidenceTrailView`) |

Schema snapshots and golden payloads live under
`tests/fixtures/contracts/v1/`.

## Stable error codes

`error.code` values are stable machine identifiers; `error.message` is
human-readable and may change. New codes may be added; existing codes are not
renamed or reused.

| Code | Meaning |
|---|---|
| `audit_bundle_failed` | Audit bundle export or generation failed. |
| `audit_verification_failed` | Audit bundle verification reported failed checks. |
| `backup_checksum_mismatch` | Backup file size or SHA-256 checksum did not match. |
| `backup_invalid` | Backup is missing, corrupt, or failed validation. |
| `backup_schema_too_new` | Backup schema revision is newer than this Synapse version supports. |
| `backup_unsupported_database` | Backup/restore only supports file-backed SQLite databases. |
| `collection_not_found` | Collection id was not found. |
| `confirmation_required` | A dry-run confirmation token is required for this hard delete. |
| `delete_target_not_found` | Deletion target id was not found. |
| `diff_failed` | Run/report diff could not be built. |
| `dossier_invalid` | Stored pipeline dossier is missing or invalid. |
| `document_not_found` | Local document was not found. |
| `evaluation_failed` | Evaluation completed with failed cases. |
| `export_checksum_mismatch` | Export archive file or manifest payload checksum did not match. |
| `export_invalid` | Export/import archive is malformed or fails validation. |
| `export_schema_unsupported` | Export schema version or database revision is unsupported. |
| `import_conflict` | Import conflicts with existing records or destinations. |
| `ingestion_failed` | Document ingestion/parsing failed. |
| `ingestion_job_not_found` | Ingestion queue job was not found. |
| `invalid_argument` | Command arguments or values are invalid. |
| `invalid_audit_bundle` | Audit bundle is missing, malformed, or inconsistent. |
| `invalid_confirmation_token` | Deletion confirmation token is malformed or does not match. |
| `invalid_json` | Input JSON could not be parsed. |
| `invalid_snapshot_section` | Diff snapshot section is malformed. |
| `local_corpus_error` | Local corpus command failed. |
| `local_discovery_failed` | Local corpus discovery failed. |
| `note_not_found` | Note id was not found. |
| `not_found` | Requested resource was not found. |
| `orphan_rows_detected` | Post-deletion foreign key or orphan consistency check failed. |
| `paper_not_found` | Paper id was not found. |
| `pattern_evaluation_failed` | Pattern benchmark completed with missing or unexpected patterns. |
| `pipeline_cancelled` | Pipeline was cancelled. |
| `pipeline_failed` | Pipeline failed during stage execution. |
| `profile_not_found` | Domain profile was not found. |
| `profile_override_invalid` | Domain profile override JSON or merge was invalid. |
| `report_invalid` | Stored local discovery report is missing or invalid. |
| `restore_failed` | Restore validation or migration failed without replacing the target. |
| `restore_target_exists` | Restore target exists and explicit replace was not requested. |
| `run_kind_mismatch` | Diff operands have different run kinds. |
| `run_not_found` | Pipeline or local run id was not found. |
| `saved_paper_not_found` | Saved paper id was not found. |
| `stale_dry_run` | Deletion state changed since dry-run; prepare a fresh manifest. |
| `subject_not_completed` | Run is not completed. |
| `tag_not_found` | Tag id or name was not found. |
| `unexpected_error` | Unexpected command failure. |
| `validation_error` | Input failed validation. |

Exit codes remain: `0` success, `1` domain/verification/runtime failure, and
`2` for Typer/Click CLI syntax errors (which may occur before `--json` can be
processed).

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
