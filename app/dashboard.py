"""Streamlit dashboard for browsing Synapse dossiers and launching runs.

This module is intentionally a thin rendering layer over ``synapse.services``.
"""

from __future__ import annotations

import streamlit as st

from synapse.services import (
    ALERT_KINDS,
    AlertService,
    CalibrationService,
    CitationMapCluster,
    CitationMapEdge,
    CitationMapNode,
    CitationMapView,
    ClaimLedgerService,
    CollectionCreate,
    CollectionKind,
    DashboardService,
    DeletionDryRun,
    DeletionService,
    DiffQuery,
    DiffReport,
    EvidenceTrailQuery,
    EvidenceTrailView,
    LibraryConnectorService,
    LibraryService,
    LocalCorpusService,
    LocalDocumentSummary,
    NoteCreate,
    OntologyService,
    RunDetail,
    RunListItem,
    RunProgress,
    RunRequest,
    create_alert_service,
    create_calibration_service,
    create_claim_ledger_service,
    create_dashboard_service,
    create_library_connector_service,
    create_library_service,
    create_local_corpus_service,
    create_ontology_service,
    parse_profile_overrides,
)

st.set_page_config(page_title="Synapse", page_icon="🧬", layout="wide")


def _render_stage_table(detail: RunDetail) -> None:
    rows = [{"Stage": stage, "Status": status} for stage, status in detail.stages.items()]
    st.dataframe(rows, hide_index=True)


def _render_run_header(detail: RunDetail) -> None:
    summary = detail.summary
    st.subheader(f"{summary.entity_a} → {summary.entity_c}")
    st.caption(f"Run `{summary.run_id}` · status `{summary.status}`")
    if summary.collection_scope is not None:
        scope = summary.collection_scope
        st.info(
            f"Collection scope: `{scope.collection_kind}` **{scope.collection_name}** "
            f"(`{scope.collection_id}`) · {scope.member_count} members · "
            f"{len(scope.eligible_pmids)} eligible PMIDs · "
            f"fingerprint `{scope.scope_fingerprint[:12]}`"
        )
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


def _citation_map_node_search_text(node: CitationMapNode) -> str:
    return " ".join(
        [
            node.id,
            node.label,
            node.pmid or "",
            node.title or "",
            node.journal or "",
            node.doi or "",
            node.authors and " ".join(node.authors) or "",
            node.side or "",
            node.entity_type or "",
            " ".join(node.bridge_ids),
        ]
    ).casefold()


def _citation_map_detail(node: CitationMapNode, cluster: CitationMapCluster | None) -> str:
    cluster_text = cluster.label if cluster is not None else "Unassigned"
    if node.kind == "paper":
        lines = [
            f"**Paper {node.pmid or node.label}** — {node.title or node.label}",
            f"- Year: {node.year if node.year is not None else 'unknown'} · "
            f"Side: {node.side or 'unknown'} · Cluster: {cluster_text}",
            f"- Authors: {', '.join(node.authors) or 'none recorded'}",
            f"- Journal: {node.journal or 'n/a'} · DOI: {node.doi or 'n/a'}",
            f"- Citations in run: {node.citation_count} · References in run: "
            f"{node.reference_count}",
        ]
        if node.cited_by_count is not None:
            lines.append(f"- Reported citations (stored metadata): {node.cited_by_count}")
        if node.bridge_ids:
            lines.append(f"- Supporting bridges: {', '.join(node.bridge_ids)}")
        return "\n".join(lines)
    if node.kind == "bridge":
        return "\n".join(
            [
                f"**Bridge {node.label}** (`{node.entity_id or node.label}`)",
                f"- Type: {node.entity_type or 'unknown'} · Rank: {node.rank or 'n/a'} · "
                f"Score: {node.score if node.score is not None else 'n/a'}",
                f"- Papers: A {node.paper_count_a or 0} · C {node.paper_count_c or 0} · "
                f"Novelty flag: {node.novelty_flag}",
                f"- Cluster: {cluster_text} · Linked papers: {len(node.paper_ids)}",
            ]
        )
    return "\n".join(
        [
            f"**Author {node.label}**",
            f"- Papers: {node.paper_count or len(node.paper_ids)} · Cluster: {cluster_text}",
            f"- Linked PMIDs: {', '.join(node.paper_ids) or '-'}",
        ]
    )


def _build_citation_map_spec(
    view: CitationMapView,
    nodes: list[CitationMapNode],
    edges: list[CitationMapEdge],
) -> dict[str, object]:
    cluster_labels = {cluster.id: cluster.label for cluster in view.clusters}
    node_rows: list[dict[str, object]] = []
    node_by_id: dict[str, dict[str, object]] = {}
    for node in nodes:
        if node.kind == "paper":
            node_size = 1.0 + min(4.0, 0.6 * (node.citation_count + 0.35 * node.reference_count))
            kind_label = "Paper"
            citation_summary = f"{node.citation_count} citations in run"
            if node.cited_by_count is not None:
                citation_summary += f" · {node.cited_by_count} reported"
            authors = ", ".join(node.authors[:4])
            if len(node.authors) > 4:
                authors += " et al."
            detail = " · ".join(part for part in (node.journal, node.doi, node.side) if part)
            short_label = node.pmid or ""
            show_label = node.citation_count + node.reference_count > 0
        elif node.kind == "bridge":
            node_size = 2.6
            kind_label = "Bridge"
            citation_summary = f"A {node.paper_count_a or 0} / C {node.paper_count_c or 0} papers"
            authors = node.entity_type or ""
            detail = f"rank {node.rank} · score {node.score}"
            short_label = node.label
            show_label = True
        else:
            node_size = 1.0 + min(1.5, 0.2 * (node.paper_count or len(node.paper_ids)))
            kind_label = "Author"
            citation_summary = f"{node.paper_count or len(node.paper_ids)} papers"
            authors = ""
            detail = "author"
            short_label = ""
            show_label = False
        row: dict[str, object] = {
            "id": node.id,
            "kind": node.kind,
            "kind_label": kind_label,
            "label": node.label,
            "pmid": node.pmid or "",
            "title": node.title or node.label,
            "authors_summary": authors or "-",
            "citation_summary": citation_summary,
            "detail": detail,
            "year_label": str(node.year) if node.year is not None else "Unknown year",
            "side": node.side or "-",
            "cluster_id": node.cluster_id or "",
            "cluster_label": cluster_labels.get(node.cluster_id or "", "Unassigned"),
            "x": node.x,
            "y": node.y,
            "node_size": node_size,
            "short_label": short_label,
            "show_label": show_label,
        }
        node_rows.append(row)
        node_by_id[node.id] = row

    edge_rows: list[dict[str, object]] = []
    for edge in edges:
        source = node_by_id.get(edge.source)
        target = node_by_id.get(edge.target)
        if source is None or target is None:
            continue
        edge_rows.append(
            {
                "x": source["x"],
                "y": source["y"],
                "x2": target["x"],
                "y2": target["y"],
                "edge_kind": edge.kind,
                "source_label": source["label"],
                "target_label": target["label"],
                "direction": "citing → cited" if edge.directed else "undirected",
                "discovered_via": edge.discovered_via or "-",
            }
        )

    x_encoding: dict[str, object] = {
        "field": "x",
        "type": "quantitative",
        "title": "Publication year",
        "scale": {"zero": False},
        "axis": {"format": ".0f", "tickMinStep": 1},
    }
    y_encoding: dict[str, object] = {
        "field": "y",
        "type": "quantitative",
        "axis": None,
        "scale": {"zero": False},
    }
    spec: dict[str, object] = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "layer": [
            {
                "data": {"values": edge_rows},
                "mark": {"type": "rule", "opacity": 0.35, "strokeWidth": 1.4},
                "encoding": {
                    "x": x_encoding,
                    "y": y_encoding,
                    "x2": {"field": "x2"},
                    "y2": {"field": "y2"},
                    "color": {
                        "field": "edge_kind",
                        "type": "nominal",
                        "title": "Edge",
                        "scale": {
                            "domain": ["citation", "authorship", "bridge"],
                            "range": ["#4c78a8", "#9c755f", "#f58518"],
                        },
                    },
                    "strokeDash": {
                        "field": "edge_kind",
                        "type": "nominal",
                        "scale": {
                            "domain": ["citation", "authorship", "bridge"],
                            "range": [[1, 0], [4, 3], [2, 2]],
                        },
                        "legend": None,
                    },
                    "tooltip": [
                        {"field": "edge_kind", "type": "nominal", "title": "Edge"},
                        {"field": "source_label", "type": "nominal", "title": "From"},
                        {"field": "target_label", "type": "nominal", "title": "To"},
                        {"field": "direction", "type": "nominal", "title": "Direction"},
                        {"field": "discovered_via", "type": "nominal", "title": "Discovered via"},
                    ],
                },
            },
            {
                "data": {"values": node_rows},
                "mark": {
                    "type": "point",
                    "filled": True,
                    "stroke": "#ffffff",
                    "strokeWidth": 0.8,
                },
                "encoding": {
                    "x": x_encoding,
                    "y": y_encoding,
                    "color": {
                        "field": "cluster_label",
                        "type": "nominal",
                        "title": "Cluster",
                        "scale": {"scheme": "tableau10"},
                    },
                    "shape": {
                        "field": "kind",
                        "type": "nominal",
                        "title": "Node type",
                        "scale": {
                            "domain": ["paper", "bridge", "author"],
                            "range": ["circle", "diamond", "triangle-up"],
                        },
                    },
                    "size": {
                        "field": "node_size",
                        "type": "quantitative",
                        "title": "Citation count",
                        "scale": {"range": [80, 500]},
                        "legend": None,
                    },
                    "tooltip": [
                        {"field": "kind_label", "type": "nominal", "title": "Type"},
                        {"field": "label", "type": "nominal", "title": "Name"},
                        {"field": "pmid", "type": "nominal", "title": "PMID"},
                        {"field": "year_label", "type": "nominal", "title": "Year"},
                        {"field": "side", "type": "nominal", "title": "Side"},
                        {"field": "cluster_label", "type": "nominal", "title": "Cluster"},
                        {"field": "citation_summary", "type": "nominal", "title": "Citations"},
                        {"field": "authors_summary", "type": "nominal", "title": "Authors"},
                        {"field": "detail", "type": "nominal", "title": "Detail"},
                    ],
                },
            },
            {
                "data": {"values": node_rows},
                "transform": [{"filter": {"field": "show_label", "equal": True}}],
                "mark": {"type": "text", "dy": -11, "fontSize": 9},
                "encoding": {
                    "x": x_encoding,
                    "y": y_encoding,
                    "text": {"field": "short_label", "type": "nominal"},
                },
            },
        ],
        "resolve": {"scale": {"x": "shared", "y": "shared"}},
    }
    return spec


def _render_citation_map(detail: RunDetail, service: DashboardService) -> None:
    summary = detail.summary
    st.subheader("Citation map")
    st.caption(
        "Timeline view over stored citation edges, paper authors, and ranked bridge entities. "
        "Node size reflects citations within this run; hover for reported citation counts when stored."
    )
    controls = st.columns(4)
    with controls[0]:
        cluster_mode = st.selectbox(
            "Cluster mode",
            options=["citation", "bridge", "author"],
            format_func=lambda value: {
                "citation": "Citation communities",
                "bridge": "Bridge groups",
                "author": "Author communities",
            }.get(str(value), str(value)),
            key="citation_map_cluster_mode",
        )
    with controls[1]:
        include_bridges = st.checkbox(
            "Show bridge nodes",
            value=True,
            key="citation_map_show_bridges",
        )
    with controls[2]:
        top_bridges = st.number_input(
            "Top bridges",
            min_value=1,
            max_value=50,
            value=10,
            step=1,
            key="citation_map_top_bridges",
            disabled=not include_bridges,
        )
    with controls[3]:
        include_authors = st.checkbox(
            "Show author nodes",
            value=False,
            key="citation_map_show_authors",
        )

    base_view = service.get_citation_map(
        summary.run_id,
        cluster_mode=cluster_mode,
        include_authors=bool(include_authors),
        include_bridges=bool(include_bridges),
        top_bridges=int(top_bridges),
    )
    year_from: int | None = None
    year_to: int | None = None
    if len(base_view.available_years) > 1:
        min_year = base_view.available_years[0]
        max_year = base_view.available_years[-1]
        selected_years = st.slider(
            "Publication year range",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
            key="citation_map_year_range",
        )
        if selected_years != (min_year, max_year):
            year_from, year_to = int(selected_years[0]), int(selected_years[1])
    elif base_view.available_years:
        st.caption(f"Publication year: {base_view.available_years[0]}")

    if year_from is not None and year_to is not None:
        view = service.get_citation_map(
            summary.run_id,
            cluster_mode=cluster_mode,
            include_authors=bool(include_authors),
            include_bridges=bool(include_bridges),
            year_from=year_from,
            year_to=year_to,
            top_bridges=int(top_bridges),
        )
    else:
        view = base_view

    metric_cols = st.columns(5)
    metric_cols[0].metric("Papers", view.paper_count)
    metric_cols[1].metric("Citation edges", view.citation_edge_count)
    metric_cols[2].metric("Clusters", len(view.clusters))
    metric_cols[3].metric("Authors", view.author_count)
    metric_cols[4].metric("Bridges", view.bridge_count)

    if "no_citation_edges_in_run" in view.warnings:
        st.info(
            "No citation edges are stored for this run yet. Citation chasing and Similar Work "
            "populate the citation graph; author and bridge nodes are still shown when available."
        )
    for warning in view.warnings:
        if warning == "no_citation_edges_in_run":
            continue
        st.caption(f"Note: {warning}")
    if view.truncated:
        st.caption("Some graph nodes or edges were capped for readability.")

    filter_cols = st.columns(2)
    with filter_cols[0]:
        search = st.text_input(
            "Search nodes",
            placeholder="PMID, title, author, journal, bridge…",
            key="citation_map_search",
        )
    with filter_cols[1]:
        selected_clusters = st.multiselect(
            "Filter clusters",
            options=[cluster.id for cluster in view.clusters],
            format_func=lambda cluster_id: next(
                (cluster.label for cluster in view.clusters if cluster.id == cluster_id),
                cluster_id,
            ),
            key="citation_map_cluster_filter",
        )

    search_text = str(search or "").strip().casefold()
    selected_cluster_set = set(selected_clusters or [])
    filtered_nodes = [
        node
        for node in view.nodes
        if (not selected_cluster_set or node.cluster_id in selected_cluster_set)
        and (not search_text or search_text in _citation_map_node_search_text(node))
    ]
    filtered_node_ids = {node.id for node in filtered_nodes}
    filtered_edges = [
        edge
        for edge in view.edges
        if edge.source in filtered_node_ids and edge.target in filtered_node_ids
    ]

    if not filtered_nodes:
        st.info("No citation-map nodes match the current filters.")
        return

    chart_spec = _build_citation_map_spec(view, filtered_nodes, filtered_edges)
    st.vega_lite_chart(
        {},
        chart_spec,
        width="stretch",
        height=560,
        key="citation_map_chart",
    )

    cluster_by_id = {cluster.id: cluster for cluster in view.clusters}
    selected_node_id = st.selectbox(
        "Inspect node",
        options=[""] + [node.id for node in filtered_nodes],
        format_func=lambda node_id: next(
            (
                f"{node.kind}: {node.label} ({node.id})"
                for node in filtered_nodes
                if node.id == node_id
            ),
            node_id,
        ),
        key="citation_map_selected_node",
    )
    if selected_node_id:
        selected_node = next(
            (node for node in filtered_nodes if node.id == selected_node_id),
            None,
        )
        if selected_node is not None:
            st.markdown(
                _citation_map_detail(
                    selected_node,
                    cluster_by_id.get(selected_node.cluster_id or ""),
                )
            )


def _safe_evidence_text(text: str, *, limit: int = 500) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        collapsed = collapsed[:limit].rstrip() + "..."
    return collapsed.replace("<", "&lt;").replace(">", "&gt;")


def _render_evidence_trail_view(view: EvidenceTrailView) -> None:
    counts = view.counts
    st.caption(
        f"Schema `{view.schema_version}` · roots {counts.roots}/{counts.roots_available} · "
        f"records {counts.records}/{counts.records_available} · verified {counts.verified} · "
        f"unverified {counts.unverified} · missing {counts.missing} · "
        f"dangling {counts.dangling} · quotes {counts.quotes} · documents {counts.documents} · "
        f"graph nodes {counts.graph_nodes}"
    )
    if view.truncated:
        st.warning("Evidence trail truncated: " + ", ".join(view.truncation_reasons or ["bounds"]))
    if not view.integrity_ok:
        st.warning(f"Evidence trail has {counts.dangling} dangling reference(s); see issues below.")
    if view.issues:
        with st.expander(f"Evidence trail issues ({len(view.issues)})"):
            for issue in view.issues[:25]:
                reference = f" ({issue.reference})" if issue.reference else ""
                st.markdown(
                    f"- `{issue.code}` [{issue.severity}]{reference}: "
                    f"{_safe_evidence_text(issue.message)}"
                )
    if not view.roots:
        st.info("No evidence trail roots matched this selection.")
        return
    for root in view.roots:
        heading = f"{root.root_kind.replace('_', ' ').title()}: {root.title} · {root.status}"
        with st.expander(heading):
            if root.summary:
                st.markdown(_safe_evidence_text(root.summary))
            if root.attributes:
                attribute_parts = [
                    f"{key}={_safe_evidence_text(str(value), limit=160)}"
                    for key, value in sorted(root.attributes.items())
                    if value not in (None, "", [], {})
                ]
                if attribute_parts:
                    st.markdown("**Attributes:** " + " · ".join(attribute_parts))
            if root.graph is not None:
                graph = root.graph
                graph_parts = [
                    "nodes: " + (", ".join(graph.node_ids) or "-"),
                    "labels: " + (", ".join(graph.labels) or "-"),
                ]
                if graph.edge is not None:
                    edge = graph.edge
                    predicate = f" ({edge.predicate})" if edge.predicate else ""
                    weight = f" weight={edge.weight:.4g}" if edge.weight is not None else ""
                    graph_parts.append(
                        f"edge: {edge.source} → {edge.target} [{edge.kind}]{predicate}{weight}"
                    )
                if graph.community_ids:
                    graph_parts.append("communities: " + ", ".join(graph.community_ids))
                if graph.path_hash:
                    graph_parts.append(
                        f"path: rank {graph.path_rank or '-'} · {graph.path_kind or '-'} · "
                        f"`{graph.path_hash[:16]}`"
                    )
                if graph.step_index is not None:
                    graph_parts.append(f"path step: {graph.step_index}")
                st.markdown("**Graph:** " + " · ".join(graph_parts))
            for record in root.records:
                lines = [f"**{record.relation}** · `{record.status}`"]
                if record.claim is not None:
                    claim = record.claim
                    claim_parts = [
                        f"{claim.subject or '-'} {claim.predicate or '-'} {claim.object or '-'}"
                    ]
                    if claim.polarity:
                        claim_parts.append(f"polarity={claim.polarity}")
                    if claim.confidence is not None:
                        claim_parts.append(f"confidence={claim.confidence:.3f}")
                    if claim.claim_key:
                        claim_parts.append(f"key={claim.claim_key}")
                    lines.append("Claim: " + " · ".join(claim_parts))
                if record.attributes:
                    lines.append(
                        "Attributes: "
                        + " · ".join(
                            f"{key}={_safe_evidence_text(str(value), limit=120)}"
                            for key, value in sorted(record.attributes.items())
                            if value not in (None, "", [], {})
                        )
                    )
                if record.quote is not None:
                    quote = record.quote
                    suffix = " (truncated)" if quote.truncated else ""
                    lines.append(
                        f"Quote ({quote.grounding_status}, verified={quote.verified}, "
                        f"method={quote.verification_method}){suffix}: "
                        f'"{_safe_evidence_text(quote.text, limit=800)}"'
                    )
                    location_parts = [f"locator={quote.source_locator}"]
                    if quote.chunk_index is not None:
                        location_parts.append(f"chunk={quote.chunk_index}")
                    if quote.section_index is not None:
                        location_parts.append(f"section={quote.section_index}")
                    if quote.page is not None:
                        location_parts.append(f"page={quote.page}")
                    if quote.start_char is not None and quote.end_char is not None:
                        location_parts.append(f"chars={quote.start_char}-{quote.end_char}")
                    if quote.quote_sha256:
                        location_parts.append(f"sha256={quote.quote_sha256[:16]}...")
                    lines.append("Location: " + " · ".join(location_parts))
                if record.document is not None:
                    document = record.document
                    doc_parts = [f"{document.id} — {_safe_evidence_text(document.title)}"]
                    if document.side:
                        doc_parts.append(f"side={document.side}")
                    if document.pmid:
                        doc_parts.append(f"pmid={document.pmid}")
                    if document.doi:
                        doc_parts.append(f"doi={document.doi}")
                    if document.filename:
                        doc_parts.append(f"file={document.filename}")
                    if document.year is not None:
                        doc_parts.append(f"year={document.year}")
                    lines.append("Document: " + " · ".join(doc_parts))
                    if document.study_metadata:
                        metadata = document.study_metadata
                        field_parts = []
                        for field in metadata.get("fields") or []:
                            if not isinstance(field, dict):
                                continue
                            field_name = field.get("field_name", "?")
                            state = field.get("state", "?")
                            if state == "reported" and field.get("value_text"):
                                field_parts.append(f"{field_name}={field.get('value_text')}")
                            else:
                                field_parts.append(f"{field_name}:{state}")
                        lines.append(
                            f"Study metadata: status={metadata.get('status')} · "
                            f"source={metadata.get('source_kind')} · "
                            + ("; ".join(field_parts) or "none")
                        )
                if record.graph is not None and record.graph != root.graph:
                    graph = record.graph
                    graph_parts = []
                    if graph.node_ids:
                        graph_parts.append("nodes=" + ",".join(graph.node_ids))
                    if graph.community_ids:
                        graph_parts.append("communities=" + ",".join(graph.community_ids))
                    if graph.edge is not None:
                        graph_parts.append(
                            f"edge={graph.edge.source}->{graph.edge.target}:{graph.edge.kind}"
                        )
                    if graph.step_index is not None:
                        graph_parts.append(f"step={graph.step_index}")
                    if graph_parts:
                        lines.append("Graph context: " + " · ".join(graph_parts))
                for issue in record.issues:
                    reference = f" ({issue.reference})" if issue.reference else ""
                    lines.append(
                        f"- Issue `{issue.code}` [{issue.severity}]{reference}: "
                        f"{_safe_evidence_text(issue.message)}"
                    )
                st.markdown("\n\n".join(lines))


def _render_evidence_trail(detail: RunDetail, service: DashboardService) -> None:
    _render_run_header(detail)
    if detail.dossier is None:
        st.info(detail.dossier_error or "This run does not have a dossier yet.")
        return
    focus_labels = {
        "all": "All evidence",
        "chain_step": "Hypothesis chain steps",
        "protocol_item": "Protocol citations",
        "bridge": "Bridge candidates",
        "bridge_path": "Bridge paths",
        "claim": "Extracted claims",
    }
    focus = st.selectbox(
        "Evidence focus",
        options=list(focus_labels),
        format_func=lambda value: focus_labels[value],
        key="evidence_focus_selector",
    )
    include_unverified = st.checkbox(
        "Include unverified and missing evidence",
        value=True,
        key="evidence_include_unverified",
    )
    try:
        view = service.get_evidence_trail(
            detail.summary.run_id,
            query=EvidenceTrailQuery(
                focus=focus,  # type: ignore[arg-type]
                include_unverified=include_unverified,
            ),
        )
    except Exception as exc:
        st.error(f"Could not build evidence trail: {exc}")
        return
    _render_evidence_trail_view(view)


def _format_diff_cell(value: object, *, truncated: bool = False) -> str:
    if value is None:
        return "-"
    text = _safe_evidence_text(str(value), limit=220)
    return text + (" (truncated)" if truncated else "")


def _render_diff_changes_table(entries: list) -> None:
    if not entries:
        st.caption("No changes.")
        return
    st.dataframe(
        [
            {
                "Change": entry.change,
                "Section": entry.section,
                "Path": entry.path,
                "Before": _format_diff_cell(entry.before, truncated=entry.before_truncated),
                "After": _format_diff_cell(entry.after, truncated=entry.after_truncated),
                "Deterministic": entry.deterministic,
                "Truncated": entry.before_truncated or entry.after_truncated,
            }
            for entry in entries
        ],
        hide_index=True,
    )


def _render_diff_report(report: DiffReport) -> None:
    assessment = report.reproducibility
    st.markdown(
        f"#### {report.left.label or report.left.id} → {report.right.label or report.right.id}"
    )
    st.caption(
        f"Schema `{report.schema_version}` · status `{assessment.status}` · "
        f"expected_differences={assessment.expected_differences} · "
        f"deterministically_reproducible={assessment.deterministically_reproducible} · "
        f"config_changed={assessment.config_changed} · "
        f"evidence_changed={assessment.evidence_changed} · "
        f"deterministic_output_changed={assessment.deterministic_output_changed} · "
        f"model_output_changed={assessment.model_output_changed}"
    )
    metric_cols = st.columns(4)
    metric_cols[0].metric("Changes", report.counts.total)
    metric_cols[1].metric("Config", report.counts.config)
    metric_cols[2].metric("Evidence", report.counts.evidence)
    metric_cols[3].metric("Model output", report.counts.model_output)
    st.markdown(
        "**Digests:** "
        f"config `{report.hashes.left.config_fingerprint}` → "
        f"`{report.hashes.right.config_fingerprint}` · "
        f"corpus `{report.hashes.left.corpus_hash}` → "
        f"`{report.hashes.right.corpus_hash}` · "
        f"evidence `{report.hashes.left.evidence_digest[:12]}` → "
        f"`{report.hashes.right.evidence_digest[:12]}` · "
        f"deterministic `{report.hashes.left.deterministic_output_digest[:12]}` → "
        f"`{report.hashes.right.deterministic_output_digest[:12]}` · "
        f"model `{report.hashes.left.model_output_digest[:12]}` → "
        f"`{report.hashes.right.model_output_digest[:12]}`"
    )
    if report.truncated:
        st.warning("Diff truncated: " + ", ".join(report.truncation_reasons or ["bounds"]))
    for note in assessment.notes:
        st.info(note)
    for warning in report.warnings:
        st.warning(warning)
    for label, entries in (
        ("Config changes", report.config_changes),
        ("Evidence changes", report.evidence_changes),
        ("Model output changes", report.model_output_changes),
    ):
        with st.expander(f"{label} ({len(entries)})"):
            _render_diff_changes_table(entries)
    if report.artifact_changes:
        with st.expander(f"Informational artifact changes ({len(report.artifact_changes)})"):
            st.dataframe(
                [
                    {
                        "Role": artifact.role,
                        "Change": artifact.change,
                        "Left SHA-256": artifact.left_sha256,
                        "Right SHA-256": artifact.right_sha256,
                        "Left bytes": artifact.left_bytes,
                        "Right bytes": artifact.right_bytes,
                    }
                    for artifact in report.artifact_changes
                ],
                hide_index=True,
            )
    if (
        not report.config_changes
        and not report.evidence_changes
        and not report.model_output_changes
        and not report.artifact_changes
    ):
        st.success("Runs are identical for all compared sections.")


def _render_compare_tab(
    service: DashboardService,
    current_run_id: str | None,
) -> None:
    st.header("Compare runs")
    st.caption(
        "Deterministic config, evidence, and model-output diffs with explicit "
        "reproducibility assessment."
    )
    mode = st.radio(
        "Run kind",
        options=["Pipeline runs", "Local runs"],
        horizontal=True,
        key="diff_run_kind",
    )
    query = DiffQuery()
    if mode == "Pipeline runs":
        items = service.list_runs(limit=100)
        if len(items) < 2:
            st.info("At least two completed pipeline runs are needed to compare.")
            return
        run_ids = [item.run_id for item in items]
        labels = {item.run_id: _run_label(item) for item in items}
        default_left = current_run_id if current_run_id in run_ids else run_ids[0]
        default_right = next(run_id for run_id in run_ids if run_id != default_left)
        left_id = st.selectbox(
            "Left pipeline run",
            options=run_ids,
            index=run_ids.index(default_left),
            format_func=lambda run_id: labels.get(run_id, run_id),
            key="diff_left_pipeline_run",
        )
        right_id = st.selectbox(
            "Right pipeline run",
            options=run_ids,
            index=run_ids.index(default_right),
            format_func=lambda run_id: labels.get(run_id, run_id),
            key="diff_right_pipeline_run",
        )
        try:
            report = service.diff_runs(left_id, right_id, query=query)
        except Exception as exc:
            st.error(f"Could not compare pipeline runs: {exc}")
            return
        _render_diff_report(report)
        return

    local_service: LocalCorpusService | None = None
    try:
        local_service = create_local_corpus_service()
        local_runs = local_service.list_local_runs(limit=100)
        if len(local_runs) < 2:
            st.info("At least two completed local runs are needed to compare.")
            return
        run_ids = [run.run_id for run in local_runs]
        labels = {
            run.run_id: f"{run.status} · {run.query[:70]} · {run.run_id[:8]}" for run in local_runs
        }
        selected_local = st.session_state.get("corpus_selected_run_id")
        default_left = selected_local if selected_local in run_ids else run_ids[0]
        default_right = next(run_id for run_id in run_ids if run_id != default_left)
        left_id = st.selectbox(
            "Left local run",
            options=run_ids,
            index=run_ids.index(default_left),
            format_func=lambda run_id: labels.get(run_id, run_id),
            key="diff_left_local_run",
        )
        right_id = st.selectbox(
            "Right local run",
            options=run_ids,
            index=run_ids.index(default_right),
            format_func=lambda run_id: labels.get(run_id, run_id),
            key="diff_right_local_run",
        )
        try:
            report = local_service.diff_runs(left_id, right_id, query=query)
        except Exception as exc:
            st.error(f"Could not compare local runs: {exc}")
            return
        _render_diff_report(report)
    except Exception as exc:
        st.error(f"Could not initialize local comparison: {exc}")
    finally:
        if local_service is not None:
            local_service.close()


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
    if detail.bridge_paths:
        st.markdown("#### Bridge paths")
        st.dataframe(
            [
                {
                    "Rank": path.rank,
                    "Kind": path.path_kind,
                    "Hops": path.hops,
                    "Score": round(path.score, 4),
                    "Path": " → ".join(path.labels or path.nodes),
                    "Communities": ", ".join(
                        community_id for community_id in path.community_ids if community_id
                    ),
                    "Crosses communities": path.crosses_communities,
                    "PMIDs": ", ".join(path.supporting_pmids),
                    "Evidence": " | ".join(path.supporting_evidence[:3]),
                }
                for path in detail.bridge_paths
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
    if detail.expansion and (
        detail.retrieval_mode != "entity_pair" or detail.expansion.get("chase_entity_roots")
    ):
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
                        "Edges": side_data.get("edges_count", 0),
                        "Paths": side_data.get("paths_count", 0),
                        "Truncated": side_data.get("truncated", False),
                    }
                )
        if expansion_rows:
            st.dataframe(expansion_rows, hide_index=True)
    if detail.citation_graph:
        graph = detail.citation_graph
        st.markdown("#### Citation graph")
        st.caption(
            f"Version `{graph.get('version', 'n/a')}` · "
            f"edges {graph.get('edges_count', 0)} · "
            f"paths {graph.get('paths_count', 0)} "
            f"(expansion {graph.get('expansion_paths_count', 0)}, "
            f"cross-corpus {graph.get('cross_corpus_paths_count', 0)}) · "
            f"errors {graph.get('error_count', 0)}"
        )
        if detail.citation_paths:
            st.dataframe(
                [
                    {
                        "Kind": path.path_kind,
                        "Side": path.side or "-",
                        "Root": path.root_pmid,
                        "Target": path.target_pmid,
                        "Depth": path.depth,
                        "Directions": " -> ".join(path.directions),
                        "Nodes": " -> ".join(path.nodes),
                    }
                    for path in detail.citation_paths
                ],
                hide_index=True,
            )
        else:
            st.caption("No persisted discovery paths.")
    if detail.similar_work:
        similar = detail.similar_work
        st.markdown("#### Similar Work")
        st.caption(
            f"Version `{similar.get('version', 'n/a')}` · "
            f"enabled {similar.get('enabled', False)} · "
            f"methods {', '.join(similar.get('methods', [])) or 'none'} · "
            f"candidates {similar.get('candidates_total', 0)} · "
            f"selected {similar.get('selected_total', 0)} · "
            f"accepted {similar.get('accepted_total', 0)}"
        )
        if detail.similar_candidates:
            st.dataframe(
                [
                    {
                        "Side": candidate.side or "-",
                        "Candidate": candidate.candidate_pmid,
                        "Anchor": candidate.anchor_pmid,
                        "Method": candidate.method,
                        "Score": round(candidate.score, 4),
                        "Shared": candidate.shared_neighbor_count,
                        "Status": candidate.status,
                        "Reason": candidate.exclusion_reason or "",
                        "Neighbors": ", ".join(candidate.shared_neighbors),
                    }
                    for candidate in detail.similar_candidates[:100]
                ],
                hide_index=True,
            )
        else:
            st.caption("No persisted Similar Work candidates.")
    for warning in detail.retrieval_warnings:
        st.warning(warning)


def _render_link_run_to_collection(
    library_service: LibraryService | None,
    *,
    run_kind: str,
    run_id: str,
) -> None:
    if library_service is None:
        return
    try:
        collections = library_service.list_collections()
    except Exception:
        return
    if not collections:
        return
    labels = {item.id: f"{item.kind.value} · {item.name}" for item in collections}
    with st.expander("Add to collection"):
        selected = st.selectbox(
            "Collection",
            options=[item.id for item in collections],
            format_func=lambda cid: labels.get(cid, cid),
            key=f"link_{run_kind}_run_collection_{run_id}",
        )
        if st.button("Link run to collection", key=f"link_{run_kind}_run_button_{run_id}"):
            try:
                if run_kind == "local":
                    linked = library_service.link_local_run(selected, run_id)
                else:
                    linked = library_service.link_run(selected, run_id)
            except Exception as exc:
                st.error(str(exc))
            else:
                st.success(f"Linked {linked.run_kind} run {linked.run_id} to {selected}.")


def _render_provenance(
    detail: RunDetail,
    service: DashboardService,
    library_service: LibraryService | None = None,
) -> None:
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
    st.markdown("#### Scoring and validation provenance")
    scoring_provenance = detail.scoring_provenance
    validation_template = str(
        scoring_provenance.get("validation_template") or provenance.validation_template or "n/a"
    )
    scoring_hash = str(
        scoring_provenance.get("scoring_profile_hash") or provenance.scoring_profile_hash or "n/a"
    )
    raw_thresholds = scoring_provenance.get("scoring_thresholds")
    thresholds = (
        raw_thresholds if isinstance(raw_thresholds, dict) else dict(provenance.scoring_thresholds)
    )
    threshold_text = ", ".join(
        f"{key}={float(value):.1f}" for key, value in sorted(thresholds.items())
    )
    st.markdown(
        f"- Domain profile: `{provenance.domain_profile}` "
        f"v`{provenance.domain_profile_version}`\n"
        f"- Validation template: `{validation_template}`\n"
        f"- Scoring profile hash: `{scoring_hash}`\n"
        f"- Novelty thresholds: {threshold_text or 'n/a'}"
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
    st.markdown("#### Universal graph and bridge paths")
    graph_manifest = detail.bridge_paths_manifest
    if graph_manifest:
        counts = graph_manifest.get("counts")
        counts = counts if isinstance(counts, dict) else {}
        graph_summary = graph_manifest.get("graph")
        graph_summary = graph_summary if isinstance(graph_summary, dict) else {}
        anchors = graph_manifest.get("anchors")
        anchors = anchors if isinstance(anchors, dict) else {}
        st.caption(
            f"Version `{graph_manifest.get('version', 'n/a')}` · "
            f"graph nodes {graph_summary.get('node_count', counts.get('nodes', 0))} · "
            f"edges {graph_summary.get('edge_count', counts.get('edges', 0))} · "
            f"communities {counts.get('communities', 0)} · "
            f"paths stored {counts.get('paths_stored', 0)} · "
            f"truncated {graph_manifest.get('truncated', False)}"
        )
        st.markdown(
            f"- Anchors: source {', '.join(anchors.get('source', [])) or '-'} → "
            f"target {', '.join(anchors.get('target', [])) or '-'}\n"
            f"- Candidates evaluated: {counts.get('candidates_evaluated', 0)}\n"
            f"- Truncation reasons: "
            f"{', '.join(graph_manifest.get('truncation_reasons', [])) or 'none'}"
        )
        communities = graph_manifest.get("communities")
        if isinstance(communities, list) and communities:
            st.dataframe(
                [
                    {
                        "Community": community.get("label", community.get("id", "")),
                        "Size": len(community.get("members", [])),
                        "Members": ", ".join(community.get("members", [])),
                    }
                    for community in communities
                    if isinstance(community, dict)
                ],
                hide_index=True,
            )
        if detail.bridge_paths:
            st.dataframe(
                [
                    {
                        "Rank": path.rank,
                        "Kind": path.path_kind,
                        "Hops": path.hops,
                        "Score": round(path.score, 4),
                        "Path": " → ".join(path.labels or path.nodes),
                        "Communities": ", ".join(
                            community_id for community_id in path.community_ids if community_id
                        ),
                        "Crosses communities": path.crosses_communities,
                        "PMIDs": ", ".join(path.supporting_pmids),
                    }
                    for path in detail.bridge_paths
                ],
                hide_index=True,
            )
    else:
        st.caption("No universal graph bridge-path provenance recorded.")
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

    _render_link_run_to_collection(
        library_service,
        run_kind="pipeline",
        run_id=detail.summary.run_id,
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


def _render_run_form(
    service: DashboardService,
    library_service: LibraryService | None = None,
) -> None:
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
    scope_collections = (
        library_service.list_collections(include_archived=False)
        if library_service is not None
        else []
    )
    scope_options: list[str | None] = [None, *[item.id for item in scope_collections]]
    scope_labels = {
        None: "Full corpus (default)",
        **{
            item.id: f"{item.kind.value} · {item.name} ({item.paper_count} papers)"
            for item in scope_collections
        },
    }
    scope_collection_id = st.selectbox(
        "Opt-in corpus scope",
        options=scope_options,
        format_func=lambda value: scope_labels.get(value, str(value)),
        key="new_scope_collection",
    )
    if scope_collection_id is not None:
        selected_scope = next(
            (item for item in scope_collections if item.id == scope_collection_id), None
        )
        if selected_scope is not None:
            st.caption(
                f"Scoped to {selected_scope.kind.value} **{selected_scope.name}** "
                f"({selected_scope.paper_count} saved papers). Uploaded manual documents are "
                "excluded from biomedical retrieval."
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
        citation_max_depth = 1
        citation_chase_entity_roots = False
        citation_max_frontier = 50
        citation_max_nodes = 500
        citation_max_edges = 5000
        citation_max_paths = 1000
        citation_max_paths_per_target = 2
        citation_max_lookups = 500
        similar_work_mode = "auto"
        similar_methods = ["bibliographic_coupling", "co_citation"]
        similar_max_anchors = 10
        similar_max_neighbors = 50
        similar_max_lookups = 100
        similar_max_candidates = 100
        similar_max_candidates_total = 200
        similar_min_shared = 1
        similar_min_score = 0.0
        similar_bibliographic_weight = 1.0
        similar_co_citation_weight = 1.0
        similar_embedding_weight = 0.5
        similar_include_query_anchors = True
        claim_extraction = False
        max_claims_per_document = 20
        claim_max_batches_per_document = 4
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
            claim_extraction = st.checkbox(
                "Extract span-verified claims from abstracts with the LLM",
                value=False,
                key="new_claim_extraction",
            )
            max_claims_per_document = st.number_input(
                "Max claims per document",
                min_value=1,
                max_value=500,
                value=20,
                step=1,
                key="new_max_claims_per_document",
            )
            claim_max_batches_per_document = st.number_input(
                "Max claim-extraction batches per document",
                min_value=1,
                max_value=50,
                value=4,
                step=1,
                key="new_claim_max_batches_per_document",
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
            else:
                citation_chase_entity_roots = st.checkbox(
                    "Chase citations from entity-query roots",
                    value=False,
                    key="new_citation_chase_entity_roots",
                )
                citation_max_depth = st.number_input(
                    "Citation chase depth",
                    min_value=1,
                    max_value=3,
                    value=1,
                    step=1,
                    key="new_citation_max_depth",
                )
            citation_max_frontier = st.number_input(
                "Citation max papers per hop",
                min_value=1,
                max_value=500,
                value=50,
                step=5,
                key="new_citation_max_frontier",
            )
            citation_max_nodes = st.number_input(
                "Citation max discovered papers",
                min_value=1,
                max_value=5000,
                value=500,
                step=50,
                key="new_citation_max_nodes",
            )
            citation_max_edges = st.number_input(
                "Citation max edges",
                min_value=1,
                max_value=50000,
                value=5000,
                step=500,
                key="new_citation_max_edges",
            )
            citation_max_paths = st.number_input(
                "Citation max paths",
                min_value=1,
                max_value=10000,
                value=1000,
                step=100,
                key="new_citation_max_paths",
            )
            citation_max_paths_per_target = st.number_input(
                "Citation max paths per target",
                min_value=1,
                max_value=10,
                value=2,
                step=1,
                key="new_citation_max_paths_per_target",
            )
            citation_max_lookups = st.number_input(
                "Citation max lookups",
                min_value=1,
                max_value=10000,
                value=500,
                step=50,
                key="new_citation_max_lookups",
            )
            similar_work_mode = st.selectbox(
                "Similar Work mode",
                options=["auto", "enabled", "disabled"],
                key="new_similar_work_mode",
            )
            similar_methods = st.multiselect(
                "Similar Work methods",
                options=["bibliographic_coupling", "co_citation", "embedding"],
                default=["bibliographic_coupling", "co_citation"],
                key="new_similar_methods",
            )
            similar_max_anchors = st.number_input(
                "Similar Work max anchors per side",
                min_value=1,
                max_value=100,
                value=10,
                step=1,
                key="new_similar_max_anchors",
            )
            similar_max_neighbors = st.number_input(
                "Similar Work max neighbors per anchor",
                min_value=1,
                max_value=500,
                value=50,
                step=5,
                key="new_similar_max_neighbors",
            )
            similar_max_lookups = st.number_input(
                "Similar Work max lookups per side",
                min_value=0,
                max_value=1000,
                value=100,
                step=10,
                key="new_similar_max_lookups",
            )
            similar_max_candidates = st.number_input(
                "Similar Work max candidates per side",
                min_value=1,
                max_value=500,
                value=100,
                step=5,
                key="new_similar_max_candidates",
            )
            similar_max_candidates_total = st.number_input(
                "Similar Work max candidates total",
                min_value=1,
                max_value=1000,
                value=200,
                step=10,
                key="new_similar_max_candidates_total",
            )
            similar_min_shared = st.number_input(
                "Similar Work min shared neighbors",
                min_value=1,
                max_value=100,
                value=1,
                step=1,
                key="new_similar_min_shared",
            )
            similar_min_score = st.number_input(
                "Similar Work min similarity score",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                format="%.2f",
                key="new_similar_min_score",
            )
            similar_bibliographic_weight = st.number_input(
                "Bibliographic coupling weight",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                key="new_similar_bibliographic_weight",
            )
            similar_co_citation_weight = st.number_input(
                "Co-citation weight",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.1,
                format="%.2f",
                key="new_similar_co_citation_weight",
            )
            similar_embedding_weight = st.number_input(
                "Embedding similarity weight",
                min_value=0.0,
                max_value=10.0,
                value=0.5,
                step=0.1,
                format="%.2f",
                key="new_similar_embedding_weight",
            )
            similar_include_query_anchors = st.checkbox(
                "Include entity-query hits as Similar Work anchors",
                value=True,
                key="new_similar_include_query_anchors",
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
            citation_max_depth=(
                int(citation_max_depth) if retrieval_mode == "entity_pair" else None
            ),
            citation_max_frontier=int(citation_max_frontier),
            citation_max_nodes=int(citation_max_nodes),
            citation_max_edges=int(citation_max_edges),
            citation_max_paths=int(citation_max_paths),
            citation_max_paths_per_target=int(citation_max_paths_per_target),
            citation_max_lookups=int(citation_max_lookups),
            citation_chase_entity_roots=bool(citation_chase_entity_roots),
            similar_work=(
                True
                if similar_work_mode == "enabled"
                else (False if similar_work_mode == "disabled" else None)
            ),
            similar_methods=",".join(similar_methods) if similar_methods else "none",
            similar_max_anchors=int(similar_max_anchors),
            similar_max_neighbors=int(similar_max_neighbors),
            similar_max_lookups=int(similar_max_lookups),
            similar_max_candidates=int(similar_max_candidates),
            similar_max_candidates_total=int(similar_max_candidates_total),
            similar_min_shared=int(similar_min_shared),
            similar_min_score=float(similar_min_score),
            similar_bibliographic_weight=float(similar_bibliographic_weight),
            similar_co_citation_weight=float(similar_co_citation_weight),
            similar_embedding_weight=float(similar_embedding_weight),
            similar_include_query_anchors=bool(similar_include_query_anchors),
            claim_extraction=bool(claim_extraction),
            max_claims_per_document=int(max_claims_per_document),
            claim_max_batches_per_document=int(claim_max_batches_per_document),
            before_year=int(before_year) if use_before_year else None,
            max_papers_per_side=int(max_papers),
            max_llm_calls=int(max_llm_calls),
            max_cost_usd=float(max_cost_usd),
            collection_id=scope_collection_id,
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


def _render_corpus_documents(service: LocalCorpusService) -> list[LocalDocumentSummary]:
    documents = service.list_documents()
    if not documents:
        st.info(
            "No uploaded documents yet. Upload a PDF, DOCX, Markdown, or text file "
            "to start a local corpus."
        )
        return []
    st.subheader("Uploaded documents")
    st.dataframe(
        [
            {
                "ID": document.document_id,
                "Title": document.title,
                "File": document.filename,
                "Type": document.media_type,
                "Sections": document.section_count,
                "Chunks": document.chunk_count,
                "References": document.reference_count,
                "Concepts": document.concept_count,
                "Claims": document.claim_count,
                "OCR": document.ocr_used,
                "Knowledge extracted": document.knowledge_extracted,
            }
            for document in documents
        ],
        hide_index=True,
    )
    doc_ids = [document.document_id for document in documents]
    labels = {
        document.document_id: f"{document.document_id} · {document.title}" for document in documents
    }
    if st.session_state.get("corpus_document_selector") not in doc_ids:
        st.session_state["corpus_document_selector"] = doc_ids[0]
    selected_id = st.selectbox(
        "Inspect document provenance",
        options=doc_ids,
        format_func=lambda doc_id: labels.get(doc_id, str(doc_id)),
        key="corpus_document_selector",
    )
    try:
        detail = service.get_document(selected_id)
    except Exception as exc:
        st.error(f"Could not load document {selected_id}: {exc}")
        return documents
    st.caption(
        f"File {detail.filename} · job {detail.job_id} · {detail.section_count} sections · "
        f"{detail.chunk_count} chunks · {detail.reference_count} references · OCR {detail.ocr_used}"
    )
    with st.expander("Document sections and chunks"):
        st.dataframe(
            [
                {
                    "Chunk": chunk.chunk_index,
                    "Section": chunk.section_index,
                    "Page": chunk.page,
                    "Text": " ".join(chunk.text.split())[:220],
                }
                for chunk in detail.chunks
            ],
            hide_index=True,
        )
    with st.expander("Document references"):
        if detail.references:
            st.dataframe(
                [
                    {
                        "Year": reference.year,
                        "Authors": reference.authors,
                        "Title": reference.title,
                        "DOI": reference.doi,
                        "PMID": reference.pmid,
                        "Raw": reference.raw_text,
                    }
                    for reference in detail.references
                ],
                hide_index=True,
            )
        else:
            st.write("No references extracted.")
    if detail.concepts:
        st.markdown("**Document concepts**")
        st.dataframe(
            [
                {
                    "Concept": concept.name,
                    "Type": concept.concept_type,
                    "Mentions": concept.mention_count,
                    "Confidence": round(concept.confidence, 3),
                }
                for concept in detail.concepts
            ],
            hide_index=True,
        )
    if detail.claims:
        st.markdown("**Document claims**")
        st.dataframe(
            [
                {
                    "Subject": claim.subject,
                    "Predicate": claim.predicate,
                    "Object": claim.object,
                    "Confidence": round(claim.confidence, 3),
                    "Chunk": claim.chunk_index,
                    "Quote": claim.evidence_quote,
                }
                for claim in detail.claims
            ],
            hide_index=True,
        )
    with st.expander("Study design and quality metadata"):
        metadata_profile = st.text_input(
            "Study metadata domain profile",
            value="engineering",
            key="corpus_metadata_profile",
        )
        study_view = None
        if st.button("Extract study metadata", key="corpus_extract_metadata_button"):
            try:
                study_view = service.extract_document_study_metadata(
                    selected_id,
                    domain_profile=metadata_profile.strip() or "engineering",
                    fallback_only=True,
                )
            except Exception as exc:
                st.error(f"Could not extract study metadata: {exc}")
            else:
                st.success(
                    f"Study metadata {study_view.status}: grounded "
                    f"{study_view.grounded_field_count}, conflicts "
                    f"{study_view.conflict_count}, unknown {study_view.unknown_count}."
                )
        if study_view is None:
            try:
                study_view = service.get_document_study_metadata(selected_id)
            except Exception as exc:
                st.error(f"Could not load study metadata: {exc}")
                study_view = None
        if study_view is not None:
            st.caption(
                f"Status `{study_view.status}` · source `{study_view.source_kind}` · "
                f"profile `{study_view.domain_profile}:{study_view.domain_profile_version}` · "
                f"grounded {study_view.grounded_field_count} · conflicts "
                f"{study_view.conflict_count} · unknown {study_view.unknown_count} · "
                f"rejected {study_view.rejected_count}"
            )
            st.dataframe(
                [
                    {
                        "Field": field.field_name,
                        "State": field.state,
                        "Value": field.value_text
                        or (
                            ", ".join(
                                str(item.get("value_text")) for item in field.conflict_candidates
                            )
                            if field.state == "conflict"
                            else "-"
                        ),
                        "Confidence": round(field.confidence, 3),
                        "Source": field.source_kind,
                        "Quotes": len(field.evidence),
                        "Quote": field.evidence[0].quote if field.evidence else "-",
                        "Chunk": field.evidence[0].chunk_index if field.evidence else None,
                    }
                    for field in study_view.fields
                ],
                hide_index=True,
            )
            for warning in study_view.warnings:
                st.warning(warning)
    return documents


def _render_local_run_detail(
    service: LocalCorpusService,
    run_id: str,
    library_service: LibraryService | None = None,
) -> None:
    try:
        detail = service.get_local_run(run_id)
    except Exception as exc:
        st.error(f"Could not load local run {run_id}: {exc}")
        return
    st.markdown(f"#### Local run `{detail.run_id}` — `{detail.status}`")
    st.caption(
        f"Query: {detail.query} · profile `{detail.domain_profile}` · documents "
        f"{', '.join(str(doc_id) for doc_id in detail.document_ids) or '-'}"
    )
    if detail.collection_scope is not None:
        scope = detail.collection_scope
        st.info(
            f"Collection scope: `{scope.collection_kind}` **{scope.collection_name}** "
            f"(`{scope.collection_id}`) · {len(scope.local_document_ids)} local documents · "
            f"fingerprint `{scope.scope_fingerprint[:12]}`"
        )
    if detail.error:
        st.error(detail.error)
    report = detail.report
    if report is None:
        st.info("This local run does not have a verified report.")
        for warning in detail.warnings:
            st.warning(warning)
        return

    st.markdown(f"**Summary:** {report.summary}")
    st.markdown("#### Local evidence trail")
    local_focus_labels = {
        "all": "All evidence",
        "hypothesis": "Hypothesis evidence",
        "structured_plan_item": "Structured plan items",
        "pattern": "Detected patterns",
        "bridge": "Bridge candidates",
        "bridge_path": "Bridge paths",
        "claim": "Extracted claims",
    }
    local_focus = st.selectbox(
        "Local evidence focus",
        options=list(local_focus_labels),
        format_func=lambda value: local_focus_labels[value],
        key=f"corpus_evidence_focus_{run_id}",
    )
    local_include_unverified = st.checkbox(
        "Include unverified and missing local evidence",
        value=True,
        key=f"corpus_evidence_include_unverified_{run_id}",
    )
    try:
        local_view = service.get_evidence_trail(
            run_id,
            query=EvidenceTrailQuery(
                focus=local_focus,  # type: ignore[arg-type]
                include_unverified=local_include_unverified,
            ),
        )
    except Exception as exc:
        st.error(f"Could not build local evidence trail: {exc}")
    else:
        _render_evidence_trail_view(local_view)
    _render_link_run_to_collection(
        library_service,
        run_kind="local",
        run_id=detail.run_id,
    )

    st.markdown("#### Local report provenance")
    st.markdown(
        f"- Domain profile: `{report.domain_profile}` v`{report.domain_profile_version}`\n"
        f"- Validation template: `{report.validation_template or 'n/a'}`\n"
        f"- Scoring profile hash: `{report.scoring_profile_hash or 'n/a'}`\n"
        f"- Graph version: `{report.graph_version}` · "
        f"pattern version: `{report.pattern_version}` · "
        f"validation plan version: `{report.validation_plan_version}`"
        + (
            f"\n- Collection scope: `{report.collection_scope.collection_id}` "
            f"({report.collection_scope.collection_name}) · fingerprint "
            f"`{report.collection_scope.scope_fingerprint}`"
            if report.collection_scope is not None
            else ""
        )
    )
    try:
        json_text = service.get_local_run_report_json(run_id)
        markdown_text = service.get_local_run_report_markdown(run_id)
    except Exception as exc:
        st.warning(f"Report artifacts unavailable: {exc}")
    else:
        download_col1, download_col2 = st.columns(2)
        with download_col1:
            st.download_button(
                "Download JSON report",
                data=json_text,
                file_name=f"local_report_{run_id[:8]}.json",
                mime="application/json",
                key="corpus_download_json",
            )
        with download_col2:
            st.download_button(
                "Download Markdown report",
                data=markdown_text,
                file_name=f"local_report_{run_id[:8]}.md",
                mime="text/markdown",
                key="corpus_download_markdown",
            )

    for index, hypothesis in enumerate(report.hypotheses, start=1):
        st.markdown(f"#### Hypothesis {index}: {hypothesis.statement}")
        st.caption(
            f"Confidence {hypothesis.confidence:.2f} · Mechanism chain: "
            + " → ".join(hypothesis.mechanism_chain)
        )
        st.markdown(f"**Rationale:** {hypothesis.rationale}")
        with st.expander(f"Hypothesis {index} assumptions, limitations, plan, and evidence"):
            st.markdown("**Assumptions**")
            for assumption in hypothesis.assumptions or ["None recorded."]:
                st.markdown(f"- {assumption}")
            st.markdown("**Limitations**")
            for limitation in hypothesis.limitations or ["None recorded."]:
                st.markdown(f"- {limitation}")
            st.markdown("**Validation plan**")
            if hypothesis.structured_plan is not None:
                plan = hypothesis.structured_plan
                st.markdown(f"**Objective:** {plan.objective}")
                for section in plan.sections:
                    st.markdown(f"**{section.title or section.name}**")
                    for item in section.items:
                        suffix = ""
                        if item.linked_steps:
                            suffix = (
                                " (steps: "
                                + ", ".join(str(step) for step in item.linked_steps)
                                + ")"
                            )
                        st.markdown(f"- **{item.title}**: {item.description}{suffix}")
                        for reference in item.evidence:
                            if reference.document_id is not None and reference.quote:
                                st.markdown(
                                    f"  - Document {reference.document_id}, "
                                    f"chunk {reference.chunk_index}: "
                                    f'"{reference.quote}"'
                                )
                            elif reference.pmid:
                                st.markdown(f"  - PMID {reference.pmid}")
            else:
                for step in hypothesis.validation_plan:
                    st.markdown(f"- {step}")
            st.markdown("**Grounded evidence**")
            for evidence in hypothesis.evidence:
                st.markdown(
                    f"- Document {evidence.document_id}, chunk {evidence.chunk_index}: "
                    f'"{evidence.quote}"'
                )

    st.markdown("#### Bridge candidates")
    if report.bridges:
        st.dataframe(
            [
                {
                    "Concept": bridge.concept,
                    "Type": bridge.concept_type,
                    "Score": round(bridge.score, 4),
                    "Documents": bridge.document_count,
                    "Mentions": bridge.mention_count,
                    "Claims": bridge.claim_count,
                }
                for bridge in report.bridges
            ],
            hide_index=True,
        )
        for bridge in report.bridges:
            if not bridge.supporting_claims:
                continue
            with st.expander(f"Supporting claims: {bridge.concept}"):
                st.dataframe(
                    [
                        {
                            "Document": claim.document_id,
                            "Subject": claim.subject,
                            "Predicate": claim.predicate,
                            "Object": claim.object,
                            "Confidence": round(claim.confidence, 3),
                            "Chunk": claim.chunk_index,
                            "Quote": claim.evidence_quote,
                        }
                        for claim in bridge.supporting_claims
                    ],
                    hide_index=True,
                )
    else:
        st.write("No bridge candidates were identified.")

    if report.relevant_concepts:
        st.markdown("**Relevant concepts:** " + ", ".join(report.relevant_concepts))

    graph = report.graph
    metric_cols = st.columns(8)
    metric_cols[0].metric("Documents", graph.document_count)
    metric_cols[1].metric("Concepts", graph.concept_count)
    metric_cols[2].metric("Claims", graph.claim_count)
    metric_cols[3].metric("Graph nodes", graph.graph_nodes)
    metric_cols[4].metric("Graph edges", graph.graph_edges)
    metric_cols[5].metric("Semantic edges", graph.semantic_edge_count)
    metric_cols[6].metric("Communities", graph.community_count)
    metric_cols[7].metric("Patterns", len(report.patterns))

    st.markdown("#### Communities")
    if report.communities:
        st.dataframe(
            [
                {
                    "Community": community.label,
                    "Size": community.size,
                    "Members": ", ".join(community.members),
                }
                for community in report.communities
            ],
            hide_index=True,
        )
    else:
        st.write("No graph communities were detected.")

    st.markdown("#### Bridge paths")
    if report.bridge_paths:
        st.dataframe(
            [
                {
                    "Rank": path.rank,
                    "Kind": path.path_kind,
                    "Hops": path.hops,
                    "Score": round(path.score, 4),
                    "Path": " → ".join(path.labels or path.nodes),
                    "Crosses communities": path.crosses_communities,
                    "Documents": ", ".join(path.supporting_documents),
                    "Claims": ", ".join(path.supporting_claims),
                    "Evidence": " | ".join(path.supporting_evidence[:3]),
                }
                for path in report.bridge_paths
            ],
            hide_index=True,
        )
    else:
        st.write("No bridge paths were identified.")

    st.markdown("#### Detected patterns")
    if report.patterns:
        st.dataframe(
            [
                {
                    "Kind": pattern.kind,
                    "Score": round(pattern.score, 4),
                    "Confidence": round(pattern.confidence, 4),
                    "Title": pattern.title,
                    "Documents": ", ".join(str(doc_id) for doc_id in pattern.document_ids),
                    "Evidence": len(pattern.evidence),
                }
                for pattern in report.patterns
            ],
            hide_index=True,
        )
        for pattern in report.patterns:
            with st.expander(f"{pattern.kind}: {pattern.title}"):
                st.markdown(pattern.summary)
                st.dataframe(
                    [
                        {
                            "Document": evidence.document_id,
                            "Chunk": evidence.chunk_index,
                            "Role": evidence.role,
                            "Polarity": evidence.effective_polarity,
                            "Quote": evidence.quote,
                        }
                        for evidence in pattern.evidence
                    ],
                    hide_index=True,
                )
    else:
        st.write("No discovery patterns were detected.")

    if report.semantic_edges:
        st.markdown("#### Semantic edges")
        st.dataframe(
            [
                {
                    "Source document": edge.source_id,
                    "Target document": edge.target_id,
                    "Score": round(edge.score, 4),
                    "Model": edge.model,
                }
                for edge in report.semantic_edges
            ],
            hide_index=True,
        )

    st.markdown("#### Evidence chunks")
    if report.evidence_chunks:
        st.dataframe(
            [
                {
                    "Document": chunk.document_id,
                    "Title": chunk.document_title,
                    "Chunk": chunk.chunk_index,
                    "Page": chunk.page,
                    "Score": round(chunk.score, 3),
                    "Lexical": round(chunk.lexical_score, 3),
                    "Semantic": round(chunk.semantic_score, 3)
                    if chunk.semantic_score is not None
                    else "-",
                    "Embedding model": chunk.embedding_model or "-",
                    "Excerpt": " ".join(chunk.text.split())[:220],
                }
                for chunk in report.evidence_chunks
            ],
            hide_index=True,
        )
    else:
        st.write("No evidence chunks selected.")
    for warning in report.warnings:
        st.warning(warning)


def _render_corpus_tab(
    service: LocalCorpusService,
    library_service: LibraryService | None = None,
) -> None:
    st.header("Local Corpus")
    st.caption(
        "Upload PDF, DOCX, Markdown, or text documents, extract grounded concepts "
        "and claims, and run local discovery without PubMed."
    )
    upload_col, process_col = st.columns([3, 1])
    with upload_col:
        uploaded_files = st.file_uploader(
            "Upload local documents",
            type=["pdf", "docx", "md", "markdown", "txt"],
            accept_multiple_files=True,
            key="corpus_upload_files",
        )
    with process_col:
        st.write("")
        st.write("")
        process_clicked = st.button("Process pending jobs", key="corpus_process_button")
    upload_clicked = st.button("Upload and process", key="corpus_upload_button")

    if upload_clicked:
        if not uploaded_files:
            st.error("Choose at least one PDF, DOCX, Markdown, or text file.")
        else:
            try:
                uploaded = [
                    service.enqueue_upload(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        media_type=getattr(uploaded_file, "type", None),
                    )
                    for uploaded_file in uploaded_files
                ]
                duplicate_count = sum(1 for job in uploaded if job.deduplicated)
                results = service.process_pending_jobs()
                failed = [result for result in results if result.status == "failed"]
                for result in failed:
                    st.error(f"{result.filename}: {result.error or 'processing failed'}")
                if not failed:
                    st.success(
                        f"Uploaded {len(uploaded)} file(s) ({duplicate_count} duplicate(s)); "
                        f"processed {len(results)} job(s)."
                    )
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    if process_clicked:
        try:
            results = service.process_pending_jobs()
            if not results:
                st.info("No pending ingestion jobs.")
            else:
                failed = [result for result in results if result.status == "failed"]
                for result in failed:
                    st.error(f"{result.filename}: {result.error or 'processing failed'}")
                if not failed:
                    st.success(f"Processed {len(results)} pending job(s).")
        except Exception as exc:
            st.error(f"Processing failed: {exc}")

    documents = _render_corpus_documents(service)
    document_ids = [document.document_id for document in documents]
    document_labels = {
        document.document_id: f"{document.document_id} · {document.title}" for document in documents
    }

    st.subheader("Local discovery")
    query = st.text_input(
        "Research question",
        placeholder="e.g. How can coolant flow prevent thermal runaway?",
        key="corpus_query_input",
    )
    corpus_scope_collections = (
        library_service.list_collections(include_archived=False)
        if library_service is not None
        else []
    )
    corpus_scope_options: list[str | None] = [
        None,
        *[item.id for item in corpus_scope_collections],
    ]
    corpus_scope_labels = {
        None: "Full uploaded corpus (default)",
        **{
            item.id: f"{item.kind.value} · {item.name} ({item.paper_count} saved papers)"
            for item in corpus_scope_collections
        },
    }
    corpus_scope_id = st.selectbox(
        "Opt-in collection scope",
        options=corpus_scope_options,
        format_func=lambda value: corpus_scope_labels.get(value, str(value)),
        key="corpus_scope_collection",
    )
    scoped_document_ids = document_ids
    scope_non_local_count = 0
    if corpus_scope_id is not None and library_service is not None:
        try:
            scope_detail = library_service.get_collection(corpus_scope_id)
        except Exception as exc:
            st.error(f"Could not load collection scope: {exc}")
            scoped_document_ids = []
        else:
            member_ids = {paper.paper_id for paper in scope_detail.papers}
            scoped_document_ids = [doc_id for doc_id in document_ids if doc_id in member_ids]
            scope_non_local_count = len(scope_detail.papers) - len(scoped_document_ids)
            if scoped_document_ids:
                st.caption(
                    f"Scoped to {scope_detail.collection.kind.value} "
                    f"**{scope_detail.collection.name}**: "
                    f"{len(scoped_document_ids)} uploaded local document(s) eligible"
                    + (
                        f"; {scope_non_local_count} non-local saved paper(s) ignored."
                        if scope_non_local_count
                        else "."
                    )
                )
            else:
                st.warning(
                    f"Collection '{scope_detail.collection.name}' has no uploaded local "
                    "documents yet; add uploaded documents to the collection or choose "
                    "Full uploaded corpus."
                )
    selected_doc_ids = st.multiselect(
        "Restrict to documents (empty uses all uploaded documents in scope)",
        options=scoped_document_ids,
        default=[],
        format_func=lambda doc_id: document_labels.get(doc_id, str(doc_id)),
        key="corpus_document_filter",
    )
    with st.expander("Advanced profile options"):
        corpus_domain_profile = st.text_input(
            "Domain profile",
            value="engineering",
            key="corpus_domain_profile",
        )
        corpus_domain_profile_file = st.text_input(
            "Domain profile file (JSON/TOML)",
            value="",
            key="corpus_domain_profile_file",
        )
        corpus_domain_profile_overrides = st.text_input(
            "Profile overrides (JSON object)",
            value="",
            key="corpus_domain_profile_overrides",
        )
    run_clicked = st.button(
        "Run local discovery",
        key="corpus_run_button",
        disabled=not documents or (corpus_scope_id is not None and not scoped_document_ids),
    )
    if run_clicked:
        if not query.strip():
            st.error("Enter a research question before running local discovery.")
        else:
            try:
                overrides = parse_profile_overrides(corpus_domain_profile_overrides)
                detail = service.run_discovery(
                    query,
                    document_ids=selected_doc_ids or None,
                    domain_profile=corpus_domain_profile.strip() or "engineering",
                    domain_profile_file=corpus_domain_profile_file.strip() or None,
                    domain_profile_overrides=overrides,
                    collection_id=corpus_scope_id,
                )
                st.session_state["corpus_selected_run_id"] = detail.run_id
                st.success(
                    f"Local discovery completed with {detail.hypothesis_count} "
                    "grounded hypothesis(es)."
                )
            except Exception as exc:
                st.error(f"Local discovery failed: {exc}")
                try:
                    latest = service.list_local_runs(limit=1)
                except Exception:
                    latest = []
                if latest:
                    st.session_state["corpus_selected_run_id"] = latest[0].run_id

    st.subheader("Local discovery runs")
    runs = service.list_local_runs()
    if not runs:
        st.info("No local corpus discovery runs yet.")
        return
    run_ids = [run.run_id for run in runs]
    labels = {run.run_id: f"{run.status} · {run.query[:70]}" for run in runs}
    requested_run_id = st.session_state.get("corpus_selected_run_id")
    if requested_run_id in run_ids:
        st.session_state["corpus_run_selector"] = requested_run_id
    elif st.session_state.get("corpus_run_selector") not in run_ids:
        st.session_state["corpus_run_selector"] = run_ids[0]
    selected_run_id = st.selectbox(
        "Select local run",
        options=run_ids,
        format_func=lambda run_id: labels.get(run_id, run_id),
        key="corpus_run_selector",
    )
    st.session_state["corpus_selected_run_id"] = selected_run_id
    _render_local_run_detail(service, selected_run_id, library_service)


def _render_claims_tab(
    service: ClaimLedgerService,
    library_service: LibraryService | None,
) -> None:
    st.header("Claims")
    st.caption(
        "Project/collection claim ledger with canonical identities, linked evidence, "
        "reviewer notes, status transitions, and verified audit history."
    )
    if library_service is None:
        st.error("Library service is unavailable; cannot load collections for claims.")
        return
    try:
        collections = library_service.list_collections(include_archived=True)
    except Exception as exc:
        st.error(f"Could not load collections: {exc}")
        return
    if not collections:
        st.info("No collections yet. Create one in the Library tab to start a claim ledger.")
        return
    labels = {
        item.id: f"{item.kind.value} · {item.name}{' (archived)' if item.archived else ''}"
        for item in collections
    }
    collection_ids = [item.id for item in collections]
    if st.session_state.get("claims_collection_selector") not in collection_ids:
        st.session_state["claims_collection_selector"] = collection_ids[0]
    collection_id = st.selectbox(
        "Select collection/project",
        options=collection_ids,
        format_func=lambda cid: labels.get(cid, cid),
        key="claims_collection_selector",
    )
    selected_collection = next(item for item in collections if item.id == collection_id)
    archived = selected_collection.archived
    if archived:
        st.warning("This collection is archived; claim ledger is read-only until unarchived.")
    with st.expander("Add claim", expanded=False):
        subject = st.text_input("Subject", key="claim_new_subject")
        predicate = st.text_input("Predicate", key="claim_new_predicate")
        object_ = st.text_input("Object", key="claim_new_object")
        polarity = st.selectbox(
            "Polarity",
            options=["positive", "negative", "neutral", "mixed"],
            key="claim_new_polarity",
        )
        qualifiers_raw = st.text_input("Qualifiers (comma-separated)", key="claim_new_qualifiers")
        with st.expander("Reviewer / initial reason"):
            reviewer = st.text_input("Reviewer", value="local", key="claim_new_reviewer")
        if st.button("Create claim", key="claim_create_button", disabled=archived):
            try:
                detail = service.create_claim(
                    collection_id,
                    subject=subject,
                    predicate=predicate,
                    object_=object_,
                    polarity=polarity,
                    qualifiers=[item.strip() for item in qualifiers_raw.split(",") if item.strip()],
                    reviewer=reviewer or "local",
                )
            except Exception as exc:
                st.error(f"Could not create claim: {exc}")
            else:
                st.success(f"Created claim {detail.claim.id}.")
                st.session_state["claims_claim_selector"] = detail.claim.id

    filter_col1, filter_col2, filter_col3 = st.columns([2, 2, 1])
    with filter_col1:
        status_filter = st.selectbox(
            "Status filter",
            options=["all", "proposed", "supported", "contested", "validated", "rejected", "stale"],
            key="claims_status_filter",
        )
    with filter_col2:
        query_filter = st.text_input("Search claims", key="claims_query_filter")
    with filter_col3:
        has_opposing = st.checkbox("Has opposing", key="claims_has_opposing")
    try:
        claims = service.list_claims(
            collection_id,
            status=None if status_filter == "all" else status_filter,
            query=query_filter or None,
            has_opposing=True if has_opposing else None,
            include_archived=True,
            limit=200,
        )
    except Exception as exc:
        st.error(f"Could not list claims: {exc}")
        return
    if not claims:
        st.info("No claims match the current filters.")
    else:
        st.dataframe(
            [
                {
                    "Claim ID": item.id,
                    "Status": item.status,
                    "Subject": item.subject,
                    "Predicate": item.predicate,
                    "Object": item.object,
                    "Polarity": item.polarity,
                    "Supporting": item.supporting_count,
                    "Opposing": item.opposing_count,
                    "Notes": item.note_count,
                    "Updated": item.updated_at,
                }
                for item in claims
            ],
            hide_index=True,
        )
        claim_ids = [item.id for item in claims]
        if st.session_state.get("claims_claim_selector") not in claim_ids:
            st.session_state["claims_claim_selector"] = claim_ids[0]
        selected_claim_id = st.selectbox(
            "Select claim",
            options=claim_ids,
            format_func=lambda cid: next(
                (
                    f"{item.status} · {item.subject} {item.predicate} {item.object}"
                    for item in claims
                    if item.id == cid
                ),
                cid,
            ),
            key="claims_claim_selector",
        )
        try:
            detail = service.get_claim(selected_claim_id)
        except Exception as exc:
            st.error(f"Could not load claim: {exc}")
            return
        claim = detail.claim
        st.markdown(f"### {claim.subject} {claim.predicate} {claim.object}")
        st.caption(
            f"`{claim.id}` · status **{claim.status}** · polarity `{claim.polarity}` · "
            f"key `{claim.claim_key}` · history verified `{detail.history_verified}`"
        )
        metric_cols = st.columns(6)
        metric_cols[0].metric("Supporting", claim.supporting_count)
        metric_cols[1].metric("Opposing", claim.opposing_count)
        metric_cols[2].metric("Context", claim.context_count)
        metric_cols[3].metric("Evidence", claim.evidence_count)
        metric_cols[4].metric("Links", claim.link_count)
        metric_cols[5].metric("Notes", claim.note_count)

        review_col1, review_col2 = st.columns([2, 2])
        with review_col1:
            if st.button("Sync extracted claims", key="claims_sync_button", disabled=archived):
                try:
                    summary = service.sync_collection_claims(collection_id)
                except Exception as exc:
                    st.error(f"Could not sync claims: {exc}")
                else:
                    st.success(
                        f"Synced claims: created {summary.created_claims}, "
                        f"existing {summary.existing_claims}, "
                        f"evidence links {summary.evidence_links_added}."
                    )
        with review_col2:
            if st.button(
                "Reconcile evidence / mark stale",
                key="claims_reconcile_button",
                disabled=archived,
            ):
                try:
                    summary = service.reconcile_collection(collection_id)
                except Exception as exc:
                    st.error(f"Could not reconcile claims: {exc}")
                else:
                    st.success(
                        f"Reconciled {summary.checked_claims} claims; "
                        f"marked {summary.stale_marked} stale."
                    )

        st.markdown("#### Evidence links")
        if detail.evidence:
            st.dataframe(
                [
                    {
                        "Stance": item.stance,
                        "Document": item.document_id,
                        "Chunk": item.chunk_index,
                        "Document claim": item.document_claim_id,
                        "Quote": item.quote,
                    }
                    for item in detail.evidence
                ],
                hide_index=True,
            )
        else:
            st.write("No linked evidence.")

        st.markdown("#### Target links")
        if detail.links:
            st.dataframe(
                [
                    {
                        "Role": link.role,
                        "Kind": link.target_kind,
                        "Target": link.target_id,
                        "Pattern": link.pattern_id or "-",
                    }
                    for link in detail.links
                ],
                hide_index=True,
            )
        else:
            st.write("No linked papers, runs, hypotheses, or patterns.")

        st.markdown("#### Reviewer notes")
        if detail.notes:
            st.dataframe(
                [
                    {
                        "Note": note.id,
                        "Title": note.title or "-",
                        "Body": note.body,
                        "Created": note.created_at,
                    }
                    for note in detail.notes
                ],
                hide_index=True,
            )
        else:
            st.write("No reviewer notes.")
        note_title = st.text_input("Note title", key="claims_note_title")
        note_body = st.text_area("Reviewer note", key="claims_note_body")
        if st.button("Add reviewer note", key="claims_add_note_button", disabled=archived):
            try:
                service.add_note(selected_claim_id, body=note_body, title=note_title or None)
            except Exception as exc:
                st.error(f"Could not add note: {exc}")
            else:
                st.success("Reviewer note added.")

        st.markdown("#### Review status")
        new_status = st.selectbox(
            "New status",
            options=["supported", "contested", "validated", "rejected", "stale"],
            key="claims_review_status",
        )
        review_reason = st.text_input("Reason (required)", key="claims_review_reason")
        review_reviewer = st.text_input("Reviewer", value="local", key="claims_review_reviewer")
        if st.button(
            "Record status transition",
            key="claims_status_button",
            disabled=archived,
        ):
            try:
                service.transition_status(
                    selected_claim_id,
                    new_status,
                    reason=review_reason,
                    reviewer=review_reviewer or "local",
                )
            except Exception as exc:
                st.error(f"Status transition rejected: {exc}")
            else:
                st.success(f"Claim status updated to {new_status}.")

        st.markdown("#### Status history")
        st.dataframe(
            [
                {
                    "Sequence": event.sequence,
                    "From": event.from_status or "-",
                    "To": event.to_status,
                    "Reason": event.reason,
                    "Reviewer": event.reviewer,
                    "At": event.created_at,
                    "Event hash": event.event_hash[:16],
                }
                for event in detail.status_history
            ],
            hide_index=True,
        )


def _render_calibration_panel(
    service: CalibrationService,
    *,
    run_id: str | None = None,
    local_run_id: str | None = None,
    paper_id: int | None = None,
) -> None:
    st.markdown("#### Evidence calibration and conflict severity")
    try:
        if run_id is not None:
            conflicts = service.assess_conflicts(run_id, local=False)
            falsification = service.falsification_for_run(run_id, local=False)
            metric_cols = st.columns(3)
            metric_cols[0].metric("Conflicts", len(conflicts))
            metric_cols[1].metric(
                "High/critical",
                sum(1 for item in conflicts if item.severity in {"high", "critical"}),
            )
            metric_cols[2].metric("Falsification signals", len(falsification.signals))
            if conflicts:
                st.dataframe(
                    [
                        {
                            "Target": item.target_id,
                            "Severity": item.severity,
                            "Severity score": item.severity_score,
                            "Support": round(item.support_score * 100, 1),
                            "Oppose": round(item.oppose_score * 100, 1),
                            "Missing inputs": len(item.missing_inputs),
                        }
                        for item in conflicts
                    ],
                    hide_index=True,
                )
            else:
                st.info("No contradictions found for this run.")
        elif local_run_id is not None:
            conflicts = service.assess_conflicts(local_run_id, local=True)
            falsification = service.falsification_for_run(local_run_id, local=True)
            st.caption(
                f"Local-run conflicts: {len(conflicts)} · falsification signals: "
                f"{len(falsification.signals)}"
            )
            if conflicts:
                st.dataframe(
                    [
                        {
                            "Target": item.target_id,
                            "Severity": item.severity,
                            "Score": item.severity_score,
                            "Support": round(item.support_score * 100, 1),
                            "Oppose": round(item.oppose_score * 100, 1),
                        }
                        for item in conflicts
                    ],
                    hide_index=True,
                )
        elif paper_id is not None:
            quality = service.get_paper_quality(paper_id)
            falsification = service.falsification_for_paper(paper_id)
            st.caption(
                f"Evidence quality `{quality.score:.1f}` · reliability "
                f"`{quality.reliability_level}` · profile "
                f"`{quality.profile_name}:{quality.profile_version}`"
            )
            st.dataframe(
                [
                    {
                        "Component": component.name,
                        "Value": round(component.value, 3),
                        "Weight": round(component.weight, 3),
                        "Contribution": round(component.contribution, 2),
                        "Explanation": component.explanation,
                    }
                    for component in quality.components
                ],
                hide_index=True,
            )
            if quality.missing_inputs:
                st.warning(
                    "Missing/unknown calibration inputs: " + ", ".join(quality.missing_inputs)
                )
            falsification = falsification
        else:
            return
        if falsification.signals:
            st.dataframe(
                [
                    {
                        "Code": signal.code,
                        "What would change the conclusion": signal.statement,
                        "Trigger": signal.trigger,
                        "Estimated impact": signal.estimated_impact,
                    }
                    for signal in falsification.signals
                ],
                hide_index=True,
            )
        else:
            st.write("No falsification signals generated.")
    except Exception as exc:
        st.error(f"Could not build calibration panel: {exc}")


def _render_ontology_panel(service: OntologyService, paper_id: int) -> None:
    st.markdown("#### Ontology mapping")
    profile = st.text_input(
        "Ontology mapping profile",
        value="engineering",
        key="corpus_ontology_profile",
    )
    if st.button("Map document ontology", key="corpus_map_ontology_button"):
        try:
            mappings = service.map_paper(
                paper_id,
                domain_profile=profile.strip() or "engineering",
            )
        except Exception as exc:
            st.error(f"Could not map ontology terms: {exc}")
        else:
            ambiguous = sum(1 for item in mappings if item.status == "ambiguous")
            mapped = sum(1 for item in mappings if item.canonical_id is not None)
            st.success(f"Mapped {mapped}/{len(mappings)} terms; ambiguous={ambiguous}.")
            if mappings:
                st.dataframe(
                    [
                        {
                            "Target": f"{item.target_kind}:{item.target_ref}",
                            "Surface": item.surface_form,
                            "Canonical ID": item.canonical_id or "-",
                            "Ontology": item.ontology or "-",
                            "Status": item.status,
                            "Confidence": round(item.confidence, 3),
                            "Candidates": len(item.candidates),
                        }
                        for item in mappings
                    ],
                    hide_index=True,
                )
                if ambiguous:
                    st.warning(
                        "Ambiguous ontology mappings require review: "
                        + ", ".join(
                            sorted(
                                {
                                    item.surface_form
                                    for item in mappings
                                    if item.status == "ambiguous"
                                }
                            )
                        )
                    )
        return
    try:
        existing = service.list_mappings(paper_id=paper_id, limit=500)
    except Exception as exc:
        st.error(f"Could not load ontology mappings: {exc}")
        return
    if existing:
        st.dataframe(
            [
                {
                    "Target": f"{item.target_kind}:{item.target_ref}",
                    "Surface": item.surface_form,
                    "Canonical ID": item.canonical_id or "-",
                    "Ontology": item.ontology or "-",
                    "Status": item.status,
                    "Confidence": round(item.confidence, 3),
                }
                for item in existing
            ],
            hide_index=True,
        )
    else:
        st.caption("No persisted ontology mappings for this document yet.")


def _render_alerts_tab(
    service: AlertService,
    library_service: LibraryService | None,
) -> None:
    st.header("Alerts")
    st.caption(
        "Deterministic baseline snapshots and new-evidence alerts for supporting/opposing "
        "evidence, contradictions, gaps, transfer candidates, and changed or retracted sources."
    )
    if library_service is None:
        st.error("Library service is unavailable; cannot load collections for alerts.")
        return
    try:
        collections = library_service.list_collections(include_archived=True)
    except Exception as exc:
        st.error(f"Could not load collections: {exc}")
        return
    if not collections:
        st.info("No collections yet. Create one in the Library tab to start tracking alerts.")
        return
    labels = {
        item.id: f"{item.kind.value} · {item.name}{' (archived)' if item.archived else ''}"
        for item in collections
    }
    collection_ids = [item.id for item in collections]
    if st.session_state.get("alerts_collection_selector") not in collection_ids:
        st.session_state["alerts_collection_selector"] = collection_ids[0]
    collection_id = st.selectbox(
        "Select collection/project",
        options=collection_ids,
        format_func=lambda cid: labels.get(cid, cid),
        key="alerts_collection_selector",
    )
    selected_collection = next(item for item in collections if item.id == collection_id)
    archived = selected_collection.archived
    if archived:
        st.warning("This collection is archived; alert baselines and review actions are read-only.")

    st.markdown("#### Capture baseline")
    label = st.text_input("Baseline label (optional)", key="alerts_baseline_label")
    if st.button("Capture baseline", key="alerts_create_baseline_button", disabled=archived):
        try:
            captured = service.capture_baseline(
                collection_id,
                label=label or None,
            )
        except Exception as exc:
            st.error(f"Could not capture baseline: {exc}")
        else:
            st.success(f"Captured baseline {captured.id} (snapshot {captured.snapshot_hash[:12]}).")
            st.session_state["alerts_baseline_selector"] = captured.id

    try:
        baselines = service.list_baselines(collection_id)
    except Exception as exc:
        st.error(f"Could not list baselines: {exc}")
        return
    if not baselines:
        st.info("No baselines captured for this collection yet.")
        return
    baseline_ids = [item.id for item in baselines]
    if st.session_state.get("alerts_baseline_selector") not in baseline_ids:
        st.session_state["alerts_baseline_selector"] = baseline_ids[0]
    baseline_labels = {
        item.id: (
            f"{item.label or item.scope_kind} · {item.snapshot_hash[:12]} · {item.created_at}"
        )
        for item in baselines
    }
    selected_baseline_id = st.selectbox(
        "Select baseline",
        options=baseline_ids,
        format_func=lambda bid: baseline_labels.get(bid, bid),
        key="alerts_baseline_selector",
    )
    selected_baseline = next(item for item in baselines if item.id == selected_baseline_id)
    st.caption(
        f"Snapshot `{selected_baseline.snapshot_hash}` · scope `{selected_baseline.scope_kind}` · "
        f"claims {selected_baseline.counts.get('claims', 0)} · "
        f"evidence {selected_baseline.counts.get('evidence', 0)} · "
        f"patterns {selected_baseline.counts.get('patterns', 0)} · "
        f"documents {selected_baseline.counts.get('documents', 0)}"
    )
    refresh_after = st.checkbox(
        "Store new snapshot as a baseline after compare",
        key="alerts_refresh_checkbox",
    )
    if st.button("Compare baseline", key="alerts_compare_button", disabled=archived):
        try:
            comparison = service.compare_baseline(
                selected_baseline_id,
                refresh=refresh_after,
            )
        except Exception as exc:
            st.error(f"Could not compare baseline: {exc}")
        else:
            if comparison.alerts:
                st.success(
                    f"Compared baseline: {len(comparison.alerts)} new alert(s) "
                    f"(snapshot {comparison.new_snapshot_hash[:12]})."
                )
            else:
                st.success(f"No new alerts (snapshot {comparison.new_snapshot_hash[:12]}).")
            for warning in comparison.warnings:
                st.info(warning)
            if comparison.refreshed_baseline_id:
                st.session_state["alerts_baseline_selector"] = comparison.refreshed_baseline_id

    st.markdown("#### Baseline history")
    st.dataframe(
        [
            {
                "Baseline": item.id,
                "Label": item.label or "-",
                "Scope": item.scope_kind,
                "Snapshot": item.snapshot_hash[:12],
                "Source": item.source_kind,
                "Created": item.created_at,
            }
            for item in baselines
        ],
        hide_index=True,
    )

    st.markdown("#### Alert feed")
    filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 2])
    with filter_col1:
        status_filter = st.selectbox(
            "Status filter",
            options=["all", "open", "acknowledged", "dismissed"],
            key="alerts_status_filter",
        )
    with filter_col2:
        kind_filter = st.selectbox(
            "Kind filter",
            options=["all", *ALERT_KINDS],
            key="alerts_kind_filter",
        )
    with filter_col3:
        query_filter = st.text_input("Search alerts", key="alerts_search_filter")
    try:
        alerts = service.list_alerts(
            collection_id,
            status=None if status_filter == "all" else status_filter,
            kind=None if kind_filter == "all" else kind_filter,
            query=query_filter or None,
            limit=200,
        )
    except Exception as exc:
        st.error(f"Could not list alerts: {exc}")
        return
    if not alerts:
        st.info("No alerts match the current filters.")
        return
    st.dataframe(
        [
            {
                "Alert": item.id,
                "Kind": item.alert_kind,
                "Status": item.status,
                "Title": item.title,
                "Subject": " ".join(
                    part for part in (item.subject, item.predicate, item.object) if part
                ),
                "Document": item.document_id or "-",
                "Claim": item.claim_key[:12] if item.claim_key else "-",
                "Created": item.created_at,
            }
            for item in alerts
        ],
        hide_index=True,
    )
    alert_ids = [item.id for item in alerts]
    if st.session_state.get("alerts_alert_selector") not in alert_ids:
        st.session_state["alerts_alert_selector"] = alert_ids[0]
    selected_alert_id = st.selectbox(
        "Select alert",
        options=alert_ids,
        format_func=lambda aid: next(
            (
                f"{item.alert_kind} · {item.status} · {item.title}"
                for item in alerts
                if item.id == aid
            ),
            aid,
        ),
        key="alerts_alert_selector",
    )
    try:
        alert = service.get_alert(selected_alert_id)
    except Exception as exc:
        st.error(f"Could not load alert: {exc}")
        return
    st.markdown(f"### {alert.title}")
    st.caption(
        f"`{alert.id}` · kind **{alert.alert_kind}** · status **{alert.status}** · "
        f"alert key `{alert.alert_key}`"
    )
    st.write(alert.summary)
    st.markdown("#### Evidence and provenance")
    if alert.evidence:
        st.dataframe(
            [
                {
                    "Document": item.get("document_id"),
                    "Paper": item.get("paper_id"),
                    "Chunk": item.get("chunk_index"),
                    "Stance/change": item.get("stance") or item.get("change_type") or "-",
                    "Quote": item.get("quote") or "-",
                    "Quote hash": item.get("quote_hash") or "-",
                    "Content hash": item.get("content_hash")
                    or item.get("source_content_hash")
                    or "-",
                }
                for item in alert.evidence
            ],
            hide_index=True,
        )
    else:
        st.write("No evidence records attached.")
    provenance = alert.provenance
    st.dataframe(
        [
            {"Field": "Baseline snapshot", "Value": provenance.get("baseline_snapshot_hash")},
            {"Field": "New snapshot", "Value": provenance.get("new_snapshot_hash")},
            {"Field": "Scope key", "Value": provenance.get("scope_key")},
            {"Field": "Change type", "Value": provenance.get("change_type")},
            {"Field": "Reason", "Value": provenance.get("reason")},
            {"Field": "Baseline id", "Value": provenance.get("baseline_id")},
            {"Field": "Comparison id", "Value": provenance.get("comparison_id")},
        ],
        hide_index=True,
    )

    st.markdown("#### Review")
    if alert.reviewer or alert.review_note:
        st.caption(
            f"Reviewed by {alert.reviewer or '-'}: {alert.review_note or '-'} "
            f"({alert.reviewed_at or '-'})"
        )
    ack_note = st.text_input("Acknowledgement note", key="alerts_ack_note")
    if st.button(
        "Acknowledge alert",
        key="alerts_ack_button",
        disabled=archived or alert.status == "dismissed",
    ):
        try:
            service.acknowledge_alert(alert.id, note=ack_note or None)
        except Exception as exc:
            st.error(f"Could not acknowledge alert: {exc}")
        else:
            st.success("Alert acknowledged.")
    dismiss_reason = st.text_input("Dismissal reason (required)", key="alerts_dismiss_reason")
    if st.button(
        "Dismiss alert",
        key="alerts_dismiss_button",
        disabled=archived or alert.status == "dismissed",
    ):
        try:
            service.dismiss_alert(alert.id, dismiss_reason)
        except Exception as exc:
            st.error(f"Could not dismiss alert: {exc}")
        else:
            st.success("Alert dismissed.")


def _library_flash(message: str) -> None:
    st.session_state["flash_message"] = message
    st.rerun()


def _render_library_connectors_section(
    service: LibraryService,
    connector_service: LibraryConnectorService | None,
    collections: list,
    selected_collection_id: str | None,
) -> None:
    if connector_service is None:
        return
    with st.expander("Import / export connectors", expanded=False):
        st.caption(
            "Import BibTeX, RIS, Zotero JSON, or document folders with DOI/PMID/content-hash "
            "deduplication; export collections with optional sidecar metadata."
        )
        import_col1, import_col2 = st.columns(2)
        with import_col1:
            import_format = st.selectbox(
                "Import format",
                options=["auto", "bibtex", "ris", "zotero", "pdf-folder"],
                key="library_import_format",
            )
            import_path = st.text_input(
                "Import file or folder path",
                key="library_import_path",
            )
        with import_col2:
            import_collection_name = st.text_input(
                "Target collection name (optional)",
                key="library_import_collection_name",
            )
            import_on_conflict = st.selectbox(
                "Conflict policy",
                options=["skip", "link-existing", "update"],
                key="library_import_on_conflict",
            )
        import_recursive = st.checkbox(
            "Recursive folder import",
            value=True,
            key="library_import_recursive",
        )
        import_dry_run = st.checkbox("Dry run", key="library_import_dry_run")
        if st.button("Import library", key="library_import_button"):
            if not import_path.strip():
                st.error("Enter a library file or document folder path.")
            else:
                try:
                    if import_format == "pdf-folder":
                        import_result = connector_service.import_pdf_folder(
                            import_path.strip(),
                            collection_id=None,
                            collection_name=import_collection_name.strip() or None,
                            recursive=import_recursive,
                            dry_run=import_dry_run,
                        )
                    else:
                        import_result = connector_service.import_file(
                            import_path.strip(),
                            format=import_format,
                            collection_name=import_collection_name.strip() or None,
                            dry_run=import_dry_run,
                            on_conflict=import_on_conflict,
                        )
                except Exception as exc:
                    st.error(f"Library import failed: {exc}")
                else:
                    job = import_result.job
                    st.success(
                        f"Import {job.status}: created {job.created_count}, "
                        f"deduplicated {job.deduplicated_count}, conflicts {job.conflict_count}, "
                        f"skipped {job.skipped_count}, warnings {job.warning_count}."
                    )
                    for warning in job.warnings[:20]:
                        st.warning(warning)
                    st.session_state["library_last_import_job"] = job.id

        st.markdown("#### Export collection")
        export_col1, export_col2 = st.columns(2)
        with export_col1:
            export_collection_ids = [item.id for item in collections]
            if (
                export_collection_ids
                and st.session_state.get("library_export_collection_selector")
                not in export_collection_ids
            ):
                st.session_state["library_export_collection_selector"] = (
                    selected_collection_id
                    if selected_collection_id in export_collection_ids
                    else export_collection_ids[0]
                )
            export_collection_id = st.selectbox(
                "Collection to export",
                options=export_collection_ids,
                format_func=lambda cid: next(
                    (item.name for item in collections if item.id == cid), str(cid)
                ),
                key="library_export_collection_selector",
                disabled=not collections,
            )
            export_format = st.selectbox(
                "Export format",
                options=["bibtex", "ris", "zotero"],
                key="library_export_format",
            )
        with export_col2:
            export_path = st.text_input(
                "Output file path",
                key="library_export_path",
            )
            export_sidecar = st.checkbox(
                "Write sidecar metadata", value=True, key="library_export_sidecar"
            )
        if st.button(
            "Export collection",
            key="library_export_button",
            disabled=export_collection_id is None or not export_path.strip(),
        ):
            try:
                export_result = connector_service.export_collection(
                    str(export_collection_id),
                    format=export_format,
                    output_path=export_path.strip(),
                    include_sidecar=export_sidecar,
                )
            except Exception as exc:
                st.error(f"Library export failed: {exc}")
            else:
                st.success(
                    f"Exported {export_result.entry_count} entries as "
                    f"{export_result.format} to {export_result.output_path}."
                )
                if export_result.sidecar_path:
                    st.caption(f"Sidecar: {export_result.sidecar_path}")
                try:
                    with open(export_result.output_path, "rb") as export_file:
                        export_bytes = export_file.read()
                except OSError:
                    export_bytes = b""
                if export_bytes:
                    st.download_button(
                        "Download export",
                        data=export_bytes,
                        file_name=export_result.output_path.rsplit("/", 1)[-1],
                        key="library_export_download_button",
                    )
                for warning in export_result.warnings:
                    st.warning(warning)

        try:
            import_jobs = connector_service.list_import_jobs(limit=20)
        except Exception as exc:
            st.error(f"Could not list import jobs: {exc}")
            import_jobs = []
        if import_jobs:
            st.markdown("#### Recent import jobs")
            st.dataframe(
                [
                    {
                        "Job": job.id,
                        "Format": job.source_format,
                        "Status": job.status,
                        "Source": job.source_name,
                        "Created": job.created_count,
                        "Deduplicated": job.deduplicated_count,
                        "Conflicts": job.conflict_count,
                        "Warnings": job.warning_count,
                        "At": job.created_at,
                    }
                    for job in import_jobs
                ],
                hide_index=True,
            )


def _render_library_tab(
    service: LibraryService,
    connector_service: LibraryConnectorService | None = None,
) -> None:
    st.header("Library")
    st.caption(
        "Organize saved papers into collections, projects, and reading lists with "
        "tags, notes, and linked pipeline/local runs."
    )
    try:
        include_archived = st.checkbox(
            "Include archived collections",
            value=False,
            key="library_include_archived",
        )
        with st.expander("Create collection", expanded=False):
            new_name = st.text_input("Name", key="library_new_name")
            new_kind = st.selectbox(
                "Kind",
                options=[kind.value for kind in CollectionKind],
                index=0,
                key="library_new_kind",
            )
            new_description = st.text_input("Description", key="library_new_description")
            if st.button("Create collection", key="library_create_button"):
                try:
                    summary = service.create_collection(
                        CollectionCreate(
                            name=new_name,
                            kind=CollectionKind(new_kind),
                            description=new_description,
                        )
                    )
                except Exception as exc:
                    st.error(f"Could not create collection: {exc}")
                else:
                    _library_flash(f"Created {summary.kind.value} {summary.id}: {summary.name}")

        collections = service.list_collections(include_archived=bool(include_archived))
        if not collections:
            st.info("No collections yet. Create one to organize saved papers and runs.")
            selected_collection_id = None
        else:
            labels = {
                item.id: (
                    f"{item.kind.value} · {item.name}{' (archived)' if item.archived else ''}"
                )
                for item in collections
            }
            collection_ids = [item.id for item in collections]
            if st.session_state.get("library_collection_selector") not in collection_ids:
                st.session_state["library_collection_selector"] = collection_ids[0]
            selected_collection_id = st.selectbox(
                "Select collection",
                options=collection_ids,
                format_func=lambda cid: labels.get(cid, cid),
                key="library_collection_selector",
            )

        _render_library_connectors_section(
            service,
            connector_service,
            collections,
            selected_collection_id,
        )

        if selected_collection_id is not None:
            detail = service.get_collection(selected_collection_id)
            collection = detail.collection
            st.markdown(f"### {collection.name}")
            state = "archived" if collection.archived else "active"
            st.caption(
                f"`{collection.kind.value}` · {state} · {collection.id} · "
                f"papers {collection.paper_count} · tags {collection.tag_count} · "
                f"notes {collection.note_count} · runs "
                f"{collection.pipeline_run_count + collection.local_run_count}"
            )
            if collection.description:
                st.markdown(collection.description)
            action_col1, action_col2 = st.columns(2)
            with action_col1:
                if collection.archived:
                    if st.button("Restore collection", key="library_unarchive_button"):
                        try:
                            service.unarchive_collection(collection.id)
                        except Exception as exc:
                            st.error(str(exc))
                        else:
                            _library_flash(f"Restored {collection.id}.")
                else:
                    if st.button("Archive collection", key="library_archive_button"):
                        try:
                            service.archive_collection(collection.id)
                        except Exception as exc:
                            st.error(str(exc))
                        else:
                            _library_flash(f"Archived {collection.id}.")
            with action_col2, st.expander("Danger zone"):
                preview_key = f"library_delete_preview_{collection.id}"
                if st.button(
                    "Preview permanent delete",
                    key="library_hard_delete_preview_button",
                ):
                    try:
                        manifest = DeletionService(engine=service.engine).prepare_delete(
                            "collection", collection.id
                        )
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        st.session_state[preview_key] = manifest.model_dump(mode="json")
                preview_payload = st.session_state.get(preview_key)
                if preview_payload:
                    try:
                        delete_preview = DeletionDryRun.model_validate(preview_payload)
                    except Exception:
                        delete_preview = None
                    if delete_preview is not None:
                        st.warning(
                            f"Permanent delete will remove {delete_preview.affected_total} rows "
                            f"and retain {delete_preview.retained_total} rows."
                        )
                        for impact in delete_preview.affected:
                            st.caption(f"remove {impact.table}: {impact.count}")
                        confirm_delete = st.checkbox(
                            "Confirm permanent delete",
                            key="library_hard_delete_confirm",
                        )
                        if st.button(
                            "Delete permanently",
                            key="library_hard_delete_button",
                            disabled=not confirm_delete,
                        ):
                            try:
                                DeletionService(engine=service.engine).execute_delete(
                                    "collection",
                                    collection.id,
                                    delete_preview.confirmation_token,
                                )
                            except Exception as exc:
                                st.session_state.pop(preview_key, None)
                                st.error(str(exc))
                            else:
                                st.session_state.pop(preview_key, None)
                                _library_flash(f"Deleted {collection.id} permanently.")

            st.markdown("#### Saved papers in collection")
            if detail.papers:
                st.dataframe(
                    [
                        {
                            "Position": paper.position,
                            "Paper ID": paper.paper_id,
                            "Saved paper ID": paper.saved_paper_id,
                            "Title": paper.title,
                            "PMID": paper.pmid or "-",
                            "DOI": paper.doi or "-",
                            "Year": paper.pub_year or "-",
                            "Tags": ", ".join(tag.name for tag in paper.tags),
                            "Notes": paper.note_count,
                        }
                        for paper in detail.papers
                    ],
                    hide_index=True,
                )
                remove_options = [paper.paper_id for paper in detail.papers]
                remove_labels = {
                    paper.paper_id: f"{paper.paper_id} · {paper.title[:60]}"
                    for paper in detail.papers
                }
                paper_to_remove = st.selectbox(
                    "Remove paper from collection",
                    options=remove_options,
                    format_func=lambda pid: remove_labels.get(pid, str(pid)),
                    key="library_remove_paper_selector",
                )
                if st.button("Remove paper", key="library_remove_paper_button"):
                    try:
                        service.remove_paper_from_collection(collection.id, int(paper_to_remove))
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        _library_flash(f"Removed paper {paper_to_remove} from {collection.id}.")
            else:
                st.write("No saved papers in this collection.")
            add_paper_col1, add_paper_col2 = st.columns([2, 1])
            with add_paper_col1:
                add_paper_id = st.text_input(
                    "Add paper by ID (auto-saves to library)",
                    key="library_add_paper_id",
                )
            with add_paper_col2:
                st.write("")
                if st.button("Add paper", key="library_add_paper_button"):
                    try:
                        paper_id = int(add_paper_id.strip())
                        added = service.add_paper_to_collection(collection.id, paper_id)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        _library_flash(f"Added paper {added.paper_id} to {collection.id}.")

            st.markdown("#### Collection tags")
            if detail.tags:
                st.dataframe(
                    [
                        {
                            "ID": tag.id,
                            "Name": tag.name,
                            "Normalized": tag.normalized_name,
                            "Color": tag.color or "-",
                        }
                        for tag in detail.tags
                    ],
                    hide_index=True,
                )
                tag_remove = st.selectbox(
                    "Remove tag from collection",
                    options=[tag.id for tag in detail.tags],
                    format_func=lambda tid: next(
                        (tag.name for tag in detail.tags if tag.id == tid),
                        tid,
                    ),
                    key="library_remove_collection_tag_selector",
                )
                if st.button("Remove tag", key="library_remove_collection_tag_button"):
                    try:
                        service.remove_tag_from_collection(collection.id, tag_remove)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        _library_flash(f"Removed tag from {collection.id}.")
            else:
                st.write("No collection tags.")
            tag_name = st.text_input("Add collection tag", key="library_collection_tag_name")
            tag_color = st.text_input(
                "Tag color (optional)",
                key="library_collection_tag_color",
            )
            if st.button("Add tag", key="library_add_collection_tag_button"):
                try:
                    tag = service.add_tag_to_collection(
                        collection.id,
                        tag_name,
                        color=tag_color or None,
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    _library_flash(f"Tagged {collection.id} with {tag.name}.")

            st.markdown("#### Collection notes")
            if detail.notes:
                st.dataframe(
                    [
                        {
                            "ID": note.id,
                            "Title": note.title or "-",
                            "Body": note.body,
                            "Updated": note.updated_at,
                        }
                        for note in detail.notes
                    ],
                    hide_index=True,
                )
                note_remove = st.selectbox(
                    "Delete note",
                    options=[note.id for note in detail.notes],
                    format_func=lambda nid: next(
                        (
                            f"{note.title or 'Note'} · {note.body[:50]}"
                            for note in detail.notes
                            if note.id == nid
                        ),
                        nid,
                    ),
                    key="library_remove_collection_note_selector",
                )
                if st.button("Delete note", key="library_delete_collection_note_button"):
                    try:
                        service.delete_note(note_remove)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        _library_flash("Deleted note.")
            else:
                st.write("No notes for this collection.")
            note_title = st.text_input("Note title (optional)", key="library_note_title")
            note_body = st.text_input("Note body", key="library_note_body")
            if st.button("Add note", key="library_add_note_button"):
                try:
                    note = service.create_note(
                        NoteCreate(
                            title=note_title or None,
                            body=note_body,
                            collection_id=collection.id,
                        )
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    _library_flash(f"Created note {note.id}.")

            st.markdown("#### Linked runs")
            if detail.runs:
                st.dataframe(
                    [
                        {
                            "Kind": run.run_kind,
                            "Run ID": run.run_id,
                            "Label": run.label,
                            "Status": run.status,
                            "Linked at": run.linked_at,
                        }
                        for run in detail.runs
                    ],
                    hide_index=True,
                )
                run_remove_options = [f"{run.run_kind}:{run.run_id}" for run in detail.runs]
                run_remove = st.selectbox(
                    "Unlink run",
                    options=run_remove_options,
                    key="library_unlink_run_selector",
                )
                if st.button("Unlink run", key="library_unlink_run_button"):
                    try:
                        kind, run_id = run_remove.split(":", 1)
                        if kind == "local":
                            service.unlink_local_run(collection.id, run_id)
                        else:
                            service.unlink_run(collection.id, run_id)
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        _library_flash(f"Unlinked run {run_remove}.")
            else:
                st.write("No linked runs.")
            link_run_id = st.text_input(
                "Link pipeline or local run ID",
                key="library_link_run_id",
            )
            link_local = st.checkbox("Local corpus run", key="library_link_run_local")
            if st.button("Link run", key="library_link_run_button"):
                try:
                    if link_local:
                        linked = service.link_local_run(collection.id, link_run_id.strip())
                    else:
                        linked = service.link_run(collection.id, link_run_id.strip())
                except Exception as exc:
                    st.error(str(exc))
                else:
                    _library_flash(
                        f"Linked {linked.run_kind} run {linked.run_id} to {collection.id}."
                    )

        st.markdown("### Saved papers library")
        saved_papers = service.list_saved_papers(limit=100)
        if saved_papers:
            st.dataframe(
                [
                    {
                        "Saved paper ID": saved.id,
                        "Paper ID": saved.paper_id,
                        "Title": saved.title,
                        "Source": saved.source,
                        "PMID": saved.pmid or "-",
                        "DOI": saved.doi or "-",
                        "Year": saved.pub_year or "-",
                        "Tags": ", ".join(tag.name for tag in saved.tags),
                        "Notes": saved.note_count,
                        "Saved at": saved.saved_at,
                    }
                    for saved in saved_papers
                ],
                hide_index=True,
            )
            unsave_selector = st.selectbox(
                "Unsave paper",
                options=[saved.id for saved in saved_papers],
                format_func=lambda sid: next(
                    (
                        f"{saved.paper_id} · {saved.title[:70]}"
                        for saved in saved_papers
                        if saved.id == sid
                    ),
                    sid,
                ),
                key="library_unsave_paper_selector",
            )
            if st.button("Unsave paper", key="library_unsave_paper_button"):
                try:
                    service.unsave_paper(unsave_selector)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    _library_flash(f"Unsaved {unsave_selector}.")
        else:
            st.write("No saved papers yet.")
        save_paper_id = st.text_input(
            "Save paper by ID",
            key="library_save_paper_id",
        )
        if st.button("Save paper", key="library_save_paper_button"):
            try:
                saved = service.save_paper(int(save_paper_id.strip()))
            except Exception as exc:
                st.error(str(exc))
            else:
                _library_flash(f"Saved paper {saved.paper_id} as {saved.id}.")
    except Exception as exc:
        st.error(f"Library unavailable: {exc}")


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

try:
    library_service = create_library_service()
    library_init_error: str | None = None
except Exception as exc:
    library_service = None
    library_init_error = str(exc)

try:
    claim_service = create_claim_ledger_service()
    claim_init_error: str | None = None
except Exception as exc:
    claim_service = None
    claim_init_error = str(exc)

try:
    connector_service = create_library_connector_service()
    connector_init_error: str | None = None
except Exception as exc:
    connector_service = None
    connector_init_error = str(exc)

try:
    calibration_service = create_calibration_service()
    calibration_init_error: str | None = None
except Exception as exc:
    calibration_service = None
    calibration_init_error = str(exc)

try:
    ontology_service = create_ontology_service()
    ontology_init_error: str | None = None
except Exception as exc:
    ontology_service = None
    ontology_init_error = str(exc)

try:
    alert_service = create_alert_service()
    alert_init_error: str | None = None
except Exception as exc:
    alert_service = None
    alert_init_error = str(exc)

(
    run_tab,
    dossier_tab,
    evidence_tab,
    citation_map_tab,
    bridges_tab,
    provenance_tab,
    compare_tab,
    corpus_tab,
    library_tab,
    claims_tab,
    alerts_tab,
) = st.tabs(
    [
        "Run New",
        "Dossier",
        "Evidence Trail",
        "Citation Map",
        "Bridges",
        "Provenance",
        "Compare",
        "Corpus",
        "Library",
        "Claims",
        "Alerts",
    ]
)

with run_tab:
    _render_run_form(service, library_service)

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

with evidence_tab:
    if detail is None:
        st.info("No run selected.")
    else:
        _render_evidence_trail(detail, service)
        if calibration_service is not None:
            _render_calibration_panel(calibration_service, run_id=detail.summary.run_id)

with citation_map_tab:
    if detail is None:
        st.info("No run selected.")
    else:
        _render_citation_map(detail, service)

with bridges_tab:
    if detail is None or detail.dossier is None:
        st.info("No bridge network available for this run.")
    else:
        _render_bridges(detail)

with provenance_tab:
    if detail is None:
        st.info("No run selected.")
    else:
        _render_provenance(detail, service, library_service)

with compare_tab:
    _render_compare_tab(service, selected_run_id)

with corpus_tab:
    try:
        local_service = create_local_corpus_service()
    except Exception as exc:
        st.error(f"Could not initialize local corpus: {exc}")
        local_service = None
    if local_service is not None:
        _render_corpus_tab(local_service, library_service)
        selected_document_id = st.session_state.get("corpus_document_selector")
        if calibration_service is not None and isinstance(selected_document_id, int):
            _render_calibration_panel(calibration_service, paper_id=selected_document_id)
        if ontology_service is not None and isinstance(selected_document_id, int):
            _render_ontology_panel(ontology_service, selected_document_id)


with claims_tab:
    if claim_service is None:
        st.error(f"Claims service unavailable: {claim_init_error}")
    else:
        _render_claims_tab(claim_service, library_service)

with alerts_tab:
    if alert_service is None:
        st.error(f"Alerts service unavailable: {alert_init_error}")
    else:
        _render_alerts_tab(alert_service, library_service)

with library_tab:
    if library_service is not None:
        if connector_service is None:
            st.warning(f"Library connectors unavailable: {connector_init_error}")
        _render_library_tab(library_service, connector_service)
    else:
        st.error(f"Could not initialize library: {library_init_error}")
