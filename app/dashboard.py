"""Streamlit dashboard for browsing Synapse dossiers and launching runs.

This module is intentionally a thin rendering layer over ``synapse.services``.
"""

from __future__ import annotations

import streamlit as st

from synapse.services import (
    DashboardService,
    RunDetail,
    RunListItem,
    RunProgress,
    RunRequest,
    create_dashboard_service,
)

st.set_page_config(page_title="Synapse", page_icon="🧬", layout="wide")


def _render_stage_table(detail: RunDetail) -> None:
    rows = [{"Stage": stage, "Status": status} for stage, status in detail.stages.items()]
    st.dataframe(rows, hide_index=True)


def _render_run_header(detail: RunDetail) -> None:
    summary = detail.summary
    st.subheader(f"{summary.entity_a} → {summary.entity_c}")
    st.caption(f"Run `{summary.run_id}` · status `{summary.status}`")
    if summary.error:
        if summary.status == "cancelled":
            st.warning(summary.error)
        else:
            st.error(summary.error)


def _render_dossier(detail: RunDetail) -> None:
    dossier = detail.dossier
    if dossier is None:
        return
    hypothesis = dossier.hypothesis
    st.subheader("Hypothesis")
    st.markdown(f"**{hypothesis.statement}**")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Confidence", f"{dossier.scores.confidence.score:.1f}/100")
    col2.metric("Novelty", f"{dossier.scores.novelty.score:.1f}/100")
    col3.metric("Novelty status", dossier.scores.novelty.status.value.replace("_", " ").title())
    col4.metric("Primary bridge", hypothesis.bridge.name)

    bridge = hypothesis.bridge
    st.markdown(
        f"**Primary bridge:** `{bridge.entity_id}` — {bridge.name} "
        f"({bridge.entity_type}), rank {bridge.rank}, score {bridge.score:.4g}, "
        f"A/C papers {bridge.paper_count_a}/{bridge.paper_count_c}, "
        f"novelty flag {bridge.novelty_flag}"
    )
    st.markdown(
        f"- A-side PMIDs: {', '.join(bridge.pmids_a) or '-'}\n"
        f"- C-side PMIDs: {', '.join(bridge.pmids_c) or '-'}"
    )

    st.markdown("#### Rationale")
    st.write(hypothesis.rationale)
    st.markdown("#### Assumptions")
    if hypothesis.assumptions:
        for assumption in hypothesis.assumptions:
            st.markdown(f"- {assumption}")
    else:
        st.write("None recorded.")
    st.markdown("#### Limitations")
    if hypothesis.limitations:
        for limitation in hypothesis.limitations:
            st.markdown(f"- {limitation}")
    else:
        st.write("None recorded.")

    if dossier.warnings:
        st.markdown("#### Warnings")
        for warning in dossier.warnings:
            st.warning(warning)

    st.markdown("### Causal chain")
    for step in hypothesis.chain:
        st.markdown(f"**Step {step.step}: {step.role} — {step.from_entity} → {step.to_entity}**")
        st.markdown(
            f"- Direction: {step.direction}\n"
            f"- Mechanism: {step.mechanism}\n"
            f"- Confidence: {step.confidence:.2f} — {step.confidence_rationale}\n"
            f"- PMIDs: {', '.join(step.pmids) or '-'}"
        )
        for quote in step.evidence_quotes:
            st.markdown(f'> "{quote.quote}" — PMID {quote.pmid}')

    st.markdown("### Scores")
    st.markdown("**Confidence components**")
    st.dataframe(
        [
            {
                "Component": component.name,
                "Value": component.value,
                "Weight": component.weight,
                "Contribution": component.contribution,
                "Explanation": component.explanation,
            }
            for component in dossier.scores.confidence.components
        ],
        hide_index=True,
    )
    st.markdown("**Novelty components**")
    st.dataframe(
        [
            {
                "Component": component.name,
                "Value": component.value,
                "Weight": component.weight,
                "Contribution": component.contribution,
                "Explanation": component.explanation,
            }
            for component in dossier.scores.novelty.components
        ],
        hide_index=True,
    )
    thresholds = dossier.scores.novelty.thresholds
    st.caption(
        "Novelty thresholds: "
        + ", ".join(f"{key}={value:.1f}" for key, value in thresholds.items())
    )

    protocol = dossier.experimental_protocol
    st.markdown("### Experimental validation protocol")
    st.markdown(f"**Objective:** {protocol.objective}")

    st.markdown("**Models**")
    st.dataframe(
        [
            {
                "Kind": model.kind,
                "Name": model.name,
                "Rationale": model.rationale,
                "Linked steps": ", ".join(str(step) for step in model.linked_steps),
                "PMIDs": ", ".join(model.pmids),
            }
            for model in protocol.models
        ],
        hide_index=True,
    )
    st.markdown("**Cell lines**")
    st.dataframe(
        [
            {
                "Name": cell_line.name,
                "Rationale": cell_line.rationale,
                "Linked steps": ", ".join(str(step) for step in cell_line.linked_steps),
                "PMIDs": ", ".join(cell_line.pmids),
            }
            for cell_line in protocol.cell_lines
        ],
        hide_index=True,
    )
    st.markdown("**Doses**")
    st.dataframe(
        [
            {
                "Context": dose.context,
                "Agent": dose.agent,
                "Dose": dose.dose,
                "Route/Exposure": dose.route_or_exposure,
                "Schedule": dose.schedule,
                "Rationale": dose.rationale,
                "Linked steps": ", ".join(str(step) for step in dose.linked_steps),
                "PMIDs": ", ".join(dose.pmids),
            }
            for dose in protocol.doses
        ],
        hide_index=True,
    )
    st.markdown("**Controls**")
    st.dataframe(
        [
            {
                "Name": control.name,
                "Kind": control.kind,
                "Rationale": control.rationale,
                "Linked steps": ", ".join(str(step) for step in control.linked_steps),
                "PMIDs": ", ".join(control.pmids),
            }
            for control in protocol.controls
        ],
        hide_index=True,
    )
    st.markdown("**Readouts**")
    st.dataframe(
        [
            {
                "Name": readout.name,
                "Method": readout.method,
                "Timepoint": readout.timepoint,
                "Expected effect": readout.expected_effect,
                "Primary": readout.primary,
                "Rationale": readout.rationale,
                "Linked steps": ", ".join(str(step) for step in readout.linked_steps),
                "PMIDs": ", ".join(readout.pmids),
            }
            for readout in protocol.readouts
        ],
        hide_index=True,
    )
    st.markdown("**Falsification criteria**")
    st.dataframe(
        [
            {
                "Criterion": criterion.criterion,
                "Refutes hypothesis if": criterion.refutes_hypothesis_if,
                "Rationale": criterion.rationale,
                "Linked readouts": ", ".join(criterion.linked_readouts),
                "Linked steps": ", ".join(str(step) for step in criterion.linked_steps),
                "PMIDs": ", ".join(criterion.pmids),
            }
            for criterion in protocol.falsification_criteria
        ],
        hide_index=True,
    )
    if protocol.timeline:
        st.markdown("**Timeline**")
        for item in protocol.timeline:
            st.markdown(f"- {item}")
    if protocol.limitations:
        st.markdown("**Protocol limitations**")
        for item in protocol.limitations:
            st.markdown(f"- {item}")


def _render_bridges(detail: RunDetail) -> None:
    dossier = detail.dossier
    if dossier is None:
        return
    st.subheader("Bridge network")
    st.dataframe(
        [
            {
                "Rank": bridge.rank,
                "Entity ID": bridge.entity_id,
                "Name": bridge.name,
                "Type": bridge.entity_type,
                "Score": bridge.score,
                "A papers": bridge.paper_count_a,
                "C papers": bridge.paper_count_c,
                "Novelty flag": bridge.novelty_flag,
                "A PMIDs": ", ".join(bridge.pmids_a),
                "C PMIDs": ", ".join(bridge.pmids_c),
            }
            for bridge in dossier.bridge_network
        ],
        hide_index=True,
    )


def _render_verification_reports(detail: RunDetail) -> None:
    dossier = detail.dossier
    if dossier is None:
        return
    verification = dossier.provenance.verification
    st.markdown("#### Verification reports")
    report_rows = []
    error_rows = []
    for name, report in (
        ("synthesis", verification.synthesis),
        ("critic", verification.critic),
        ("protocol", verification.protocol),
    ):
        report_rows.append(
            {
                "Stage": name,
                "Passed": report.passed,
                "Checked PMIDs": len(report.checked_pmids),
                "Errors": len(report.errors),
            }
        )
        for error in report.errors:
            error_rows.append(
                {
                    "Stage": name,
                    "Code": error.code,
                    "Step": error.step,
                    "PMID": error.pmid,
                    "Message": error.message,
                }
            )
    st.dataframe(report_rows, hide_index=True)
    if error_rows:
        st.dataframe(error_rows, hide_index=True)


def _render_retrieval_provenance(detail: RunDetail) -> None:
    st.markdown("#### Retrieval provenance")
    st.markdown(
        f"- Domain profile: `{detail.domain_profile}` "
        f"v`{detail.domain_profile_version}`\n"
        f"- Mode: `{detail.retrieval_mode}`"
    )
    if detail.seeds:
        seed_rows = []
        for side in ("A", "C"):
            for seed in detail.seeds.get(side, []):
                seed_rows.append(
                    {
                        "Side": side,
                        "Input": seed.input,
                        "Resolved PMID": seed.resolved_pmid or "-",
                        "Status": seed.status,
                    }
                )
        if seed_rows:
            st.dataframe(seed_rows, hide_index=True)
    if detail.retrieval_mode != "entity_pair" and detail.expansion:
        directions = detail.expansion.get("directions", [])
        st.markdown(
            f"- Expansion directions: {', '.join(str(item) for item in directions) or 'none'}"
            f" · max hops: {detail.expansion.get('max_hops', 'n/a')}"
        )
        expansion_rows = []
        for side in ("A", "C"):
            side_data = detail.expansion.get(side)
            if isinstance(side_data, dict):
                expansion_rows.append(
                    {
                        "Side": side,
                        "Expanded sources": side_data.get("source_papers_expanded", 0),
                        "Raw records": side_data.get("raw_records", 0),
                        "Candidates": side_data.get("candidate_count", 0),
                        "Accepted": side_data.get("accepted_pmids", 0),
                        "Filtered by date": side_data.get("filtered_by_date_bounds", 0),
                        "Truncated": side_data.get("truncated", False),
                    }
                )
        if expansion_rows:
            st.dataframe(expansion_rows, hide_index=True)
    for warning in detail.retrieval_warnings:
        st.warning(warning)


def _render_provenance(detail: RunDetail, service: DashboardService) -> None:
    summary = detail.summary
    _render_run_header(detail)
    st.markdown("#### Stage statuses")
    _render_stage_table(detail)
    _render_retrieval_provenance(detail)
    if detail.dossier is None:
        if detail.dossier_error:
            st.info(detail.dossier_error)
        return

    dossier = detail.dossier
    provenance = dossier.provenance
    st.markdown("#### Corpus")
    st.markdown(
        f"- Scope key: `{provenance.corpus_scope_key}`\n"
        f"- Corpus hash: `{provenance.corpus_hash or 'n/a'}`\n"
        f"- Pipeline version: `{dossier.pipeline_version}`\n"
        f"- Generated at: {dossier.generated_at}"
    )
    st.markdown("#### Models, prompts, and rubrics")
    st.dataframe(
        [
            {"Kind": "Model", "Name": "Synthesis", "Value": provenance.models.synthesis},
            {"Kind": "Model", "Name": "Critic", "Value": provenance.models.critic},
            {"Kind": "Model", "Name": "Protocol", "Value": provenance.models.protocol},
            {
                "Kind": "Prompt",
                "Name": "Synthesis",
                "Value": provenance.prompt_versions.synthesis,
            },
            {"Kind": "Prompt", "Name": "Critic", "Value": provenance.prompt_versions.critic},
            {"Kind": "Prompt", "Name": "Protocol", "Value": provenance.prompt_versions.protocol},
            {
                "Kind": "Rubric",
                "Name": "Confidence",
                "Value": provenance.rubrics.confidence,
            },
            {"Kind": "Rubric", "Name": "Novelty", "Value": provenance.rubrics.novelty},
            {
                "Kind": "Rubric",
                "Name": "Bridge scoring",
                "Value": provenance.rubrics.bridge_scoring,
            },
        ],
        hide_index=True,
    )
    st.markdown("#### Pipeline provenance")
    st.markdown(
        "- Stage statuses: "
        + ", ".join(f"{stage}={status}" for stage, status in provenance.stage_statuses.items())
    )
    st.markdown("- Manifest keys: " + ", ".join(provenance.manifest_keys))
    _render_verification_reports(detail)

    critic = provenance.critic
    st.markdown("#### Critic")
    st.markdown(
        f"- Verdict: **{critic.verdict}**\n"
        f"- Confidence: {critic.confidence:.2f}\n"
        f"- Summary: {critic.summary}"
    )
    if critic.issues:
        st.dataframe(
            [
                {
                    "Step": issue.step,
                    "Severity": issue.severity,
                    "Issue": issue.issue,
                    "Suggestion": issue.suggestion,
                }
                for issue in critic.issues
            ],
            hide_index=True,
        )

    st.markdown("#### Citations")
    st.dataframe(
        [
            {
                "PMID": citation.pmid,
                "Title": citation.title,
                "Authors": ", ".join(citation.authors),
                "Journal": citation.journal,
                "Year": citation.pub_year,
                "Side": citation.side,
                "DOI": citation.doi,
                "Used in": ", ".join(citation.used_in),
            }
            for citation in dossier.citations
        ],
        hide_index=True,
    )

    st.markdown("#### Artifacts")
    if detail.dossier_json_path:
        st.markdown(f"- JSON path: `{detail.dossier_json_path}`")
    if detail.dossier_markdown_path:
        st.markdown(f"- Markdown path: `{detail.dossier_markdown_path}`")
    json_text = service.get_dossier_json(summary.run_id)
    markdown_text = service.get_dossier_markdown(summary.run_id)
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download dossier JSON",
        data=json_text,
        file_name=f"{summary.run_id}_dossier.json",
        mime="application/json",
        key="download_dossier_json",
    )
    col2.download_button(
        "Download dossier Markdown",
        data=markdown_text,
        file_name=f"{summary.run_id}_dossier.md",
        mime="text/markdown",
        key="download_dossier_markdown",
    )


def _run_label(item: RunListItem) -> str:
    marker = " · dossier" if item.has_dossier else ""
    mode = f" · {item.retrieval_mode}" if item.retrieval_mode != "entity_pair" else ""
    return f"{item.entity_a} → {item.entity_c} · {item.status} · {item.run_id[:8]}{mode}{marker}"


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    total = int(max(0, seconds))
    minutes, remainder = divmod(total, 60)
    if minutes:
        return f"{minutes}m {remainder:02d}s"
    return f"{remainder}s"


def _render_run_progress(progress: RunProgress) -> None:
    elapsed = _format_duration(progress.elapsed_seconds)
    summary_parts = [
        f"Run `{progress.run_id[:8]}`",
        f"mode `{progress.retrieval_mode}`",
        f"elapsed {elapsed}",
    ]
    if progress.llm_budget_calls is not None:
        summary_parts.append(f"LLM calls {progress.llm_calls}/{progress.llm_budget_calls}")
    else:
        summary_parts.append(f"LLM calls {progress.llm_calls}")
    cost_text = f"cost ${progress.llm_cost_usd:.4f}"
    if progress.llm_budget_cost_usd is not None:
        cost_text += f" / ${progress.llm_budget_cost_usd:.2f}"
    summary_parts.append(cost_text)
    st.markdown(" · ".join(summary_parts))
    st.progress(
        max(0.0, min(1.0, progress.progress_ratio)),
        text=f"{progress.completed_stages}/{progress.total_stages} stages complete",
    )

    icons = {
        "completed": "✅",
        "running": "⏳",
        "failed": "❌",
        "cancelled": "⛔",
        "pending": "⬜",
    }
    if progress.stages:
        columns = st.columns(len(progress.stages))
        for column, stage in zip(columns, progress.stages, strict=True):
            with column:
                icon = icons.get(stage.status, "⬜")
                st.markdown(f"**{icon} {stage.label}**")
                stage_line = f"`{stage.status}`"
                if stage.duration_seconds is not None:
                    stage_line += f" · {stage.duration_seconds:.1f}s"
                st.caption(stage_line)
                if stage.summary:
                    st.caption(stage.summary)
                if stage.error:
                    st.error(stage.error)

    if progress.warnings:
        with st.expander(f"Warnings ({len(progress.warnings)})"):
            for warning in progress.warnings:
                st.warning(warning)

    with st.expander("Stage details"):
        st.dataframe(
            [
                {
                    "Stage": stage.label,
                    "Status": stage.status,
                    "Attempts": stage.attempts,
                    "Duration": _format_duration(stage.duration_seconds),
                    "Summary": stage.summary or "",
                    "Error": stage.error or "",
                }
                for stage in progress.stages
            ],
            hide_index=True,
        )

    if progress.events:
        st.markdown("**Live progress log**")
        st.dataframe(
            [
                {
                    "Time": event.timestamp[11:19]
                    if len(event.timestamp) >= 19
                    else event.timestamp,
                    "Message": event.message,
                }
                for event in progress.events[-50:]
            ],
            hide_index=True,
        )


@st.fragment(run_every=1.0)
def _render_active_job(service: DashboardService, job_id: str) -> None:
    job = service.get_job(job_id)
    if job is None:
        st.session_state.pop("active_job_id", None)
        st.warning("The running pipeline job is no longer tracked.")
        return
    if job.state == "running":
        if job.progress is not None:
            _render_run_progress(job.progress)
        else:
            st.info("Pipeline is starting...")
        if job.cancel_requested:
            st.info("Stopping pipeline gracefully after the current operation...")
            st.button("Stopping...", disabled=True, key="stop_pipeline_pending")
        else:
            if st.button("Stop pipeline", key="stop_pipeline_button"):
                service.cancel_job(job_id)
                st.rerun()
        return

    st.session_state.pop("active_job_id", None)
    if job.run_id is not None:
        st.session_state["pending_run_id"] = job.run_id
    if job.state == "completed":
        st.session_state["flash_message"] = (
            "Reused cached completed run." if job.cached else "Run completed and dossier generated."
        )
    elif job.state == "cancelled":
        st.session_state["flash_warning"] = (
            "Run cancelled gracefully. Completed stages were saved and will be reused "
            "if you run the same query again."
        )
    else:
        st.session_state["flash_error"] = job.error or "Run failed."
    st.rerun()


def _render_run_form(service: DashboardService) -> None:
    active_job_id = st.session_state.get("active_job_id")
    if active_job_id:
        st.subheader("Run in progress")
        _render_active_job(service, active_job_id)
        return
    st.subheader("Run a new discovery")
    mode_labels = {
        "entity_pair": "Entity pair (A → C)",
        "seed_papers": "Seed papers (A and C seed groups)",
        "hybrid": "Hybrid (entity queries + seed papers)",
    }
    retrieval_mode = st.selectbox(
        "Retrieval mode",
        options=list(mode_labels),
        format_func=lambda mode: mode_labels[mode],
        key="new_retrieval_mode",
    )
    with st.form("new_run_form"):
        if retrieval_mode == "seed_papers":
            entity_a = st.text_input("Topic label A (optional)", key="new_entity_a")
            entity_c = st.text_input("Topic label C (optional)", key="new_entity_c")
        else:
            entity_a = st.text_input("Entity A (intervention)", key="new_entity_a")
            entity_c = st.text_input("Entity C (endpoint / disease)", key="new_entity_c")
        seed_a_text = ""
        seed_c_text = ""
        if retrieval_mode != "entity_pair":
            seed_a_text = st.text_area(
                "Seed papers for side A (one PMID or DOI per line)",
                key="new_seed_a",
            )
            seed_c_text = st.text_area(
                "Seed papers for side C (one PMID or DOI per line)",
                key="new_seed_c",
            )
        use_before_year = st.checkbox(
            "Apply publication year cutoff", value=False, key="new_use_before_year"
        )
        st.caption("The before-year value is used only when this box is checked.")
        before_year = st.number_input(
            "Before year (exclusive)",
            min_value=1800,
            max_value=2200,
            value=1986,
            step=1,
            key="new_before_year",
        )
        seed_expansion = "both"
        seed_max_hops = 1
        seed_results_per_seed = 25
        with st.expander("Advanced limits"):
            max_papers = st.number_input(
                "Max papers per side",
                min_value=1,
                max_value=5000,
                value=200,
                step=10,
                key="new_max_papers",
            )
            max_llm_calls = st.number_input(
                "Max LLM calls",
                min_value=1,
                max_value=1000,
                value=8,
                step=1,
                key="new_max_llm_calls",
            )
            max_cost_usd = st.number_input(
                "Max cost (USD)",
                min_value=0.0,
                max_value=1000.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                key="new_max_cost_usd",
            )
            if retrieval_mode != "entity_pair":
                seed_expansion = st.selectbox(
                    "Seed expansion direction",
                    options=["both", "references", "citations", "none"],
                    key="new_seed_expansion",
                )
                seed_max_hops = st.number_input(
                    "Seed expansion hops",
                    min_value=1,
                    max_value=3,
                    value=1,
                    step=1,
                    key="new_seed_max_hops",
                )
                seed_results_per_seed = st.number_input(
                    "Seed results per seed",
                    min_value=1,
                    max_value=500,
                    value=25,
                    step=5,
                    key="new_seed_results_per_seed",
                )
        submitted = st.form_submit_button("Run pipeline")

    if not submitted:
        return
    try:
        request = RunRequest(
            entity_a=entity_a,
            entity_c=entity_c,
            retrieval_mode=retrieval_mode,
            seed_a_text=seed_a_text,
            seed_c_text=seed_c_text,
            seed_expansion=seed_expansion,
            seed_max_hops=int(seed_max_hops),
            seed_results_per_seed=int(seed_results_per_seed),
            before_year=int(before_year) if use_before_year else None,
            max_papers_per_side=int(max_papers),
            max_llm_calls=int(max_llm_calls),
            max_cost_usd=float(max_cost_usd),
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    job = service.start_run(request)
    if job.job_id:
        st.session_state["active_job_id"] = job.job_id
        st.rerun()
        return
    st.error(job.error or "Run failed.")


st.title("Synapse")
st.caption("Literature-based discovery dashboard — A → B → C hypothesis dossiers")

try:
    service = create_dashboard_service()
except Exception as exc:
    st.error(f"Could not initialize Synapse: {exc}")
    st.stop()

flash_message = st.session_state.pop("flash_message", None)
if flash_message:
    st.success(flash_message)
flash_warning = st.session_state.pop("flash_warning", None)
if flash_warning:
    st.warning(flash_warning)
flash_error = st.session_state.pop("flash_error", None)
if flash_error:
    st.error(flash_error)

st.sidebar.header("Runs")
if st.sidebar.button("Refresh runs", key="refresh_runs"):
    st.rerun()

runs = service.list_runs()
selected_run_id: str | None = None
pending_run_id = st.session_state.pop("pending_run_id", None)
if runs:
    run_ids = [item.run_id for item in runs]
    if pending_run_id in run_ids:
        st.session_state["selected_run_id"] = pending_run_id
        st.session_state["run_selector"] = pending_run_id
    stored_selection = st.session_state.get("selected_run_id")
    if stored_selection not in run_ids:
        default_item = next(
            (item for item in runs if item.status == "completed" and item.has_dossier),
            runs[0],
        )
        st.session_state["selected_run_id"] = default_item.run_id
        st.session_state["run_selector"] = default_item.run_id
    elif st.session_state.get("run_selector") not in run_ids:
        st.session_state["run_selector"] = stored_selection
    labels = {item.run_id: _run_label(item) for item in runs}
    selected_run_id = st.sidebar.selectbox(
        "Select run",
        options=run_ids,
        index=run_ids.index(st.session_state["selected_run_id"]),
        format_func=lambda run_id: labels[run_id],
        key="run_selector",
    )
    st.session_state["selected_run_id"] = selected_run_id
else:
    st.sidebar.info("No runs yet. Start one in the Run New tab.")

detail: RunDetail | None = None
if selected_run_id is not None:
    try:
        detail = service.get_run(selected_run_id)
    except LookupError as exc:
        st.error(str(exc))

run_tab, dossier_tab, bridges_tab, provenance_tab = st.tabs(
    ["Run New", "Dossier", "Bridges", "Provenance"]
)

with run_tab:
    _render_run_form(service)

with dossier_tab:
    if detail is None:
        st.info(
            "No completed dossier found. Enter entities in Run New or select a run from the sidebar."
        )
    else:
        _render_run_header(detail)
        _render_stage_table(detail)
        if detail.dossier is not None:
            _render_dossier(detail)
        else:
            st.info(detail.dossier_error or "This run does not have a dossier yet.")

with bridges_tab:
    if detail is None or detail.dossier is None:
        st.info("No bridge network available for this run.")
    else:
        _render_bridges(detail)

with provenance_tab:
    if detail is None:
        st.info("No run selected.")
    else:
        _render_provenance(detail, service)
