"""Stakeholder explanation panel: generate only on explicit user action."""

from __future__ import annotations

import html
import re

import streamlit as st

from dashboard.data.loader import HullBundle
from dashboard.data.schema import PROVIDERS, STAKEHOLDER_HELP, STAKEHOLDERS
from dashboard.llm.anthropic_provider import AnthropicProvider
from dashboard.llm.attribution_evidence import build_local_attribution_evidence
from dashboard.llm.base import LLMResponse
from dashboard.llm.cache import cache_get, cache_put, evidence_hash
from dashboard.llm.evidence_builder import build_evidence
from dashboard.llm.openai_provider import OpenAIProvider
from dashboard.llm.prompt import GEOSMILE_SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION


def _providers_for(choice: str) -> list:
    if choice == "anthropic":
        return [AnthropicProvider()]
    return [OpenAIProvider()]


def _generate(
    provider,
    evidence: dict,
    stakeholder: dict,
    user_question: str | None,
    *,
    force: bool,
) -> LLMResponse:
    key = evidence_hash(
        provider=provider.name,
        model=provider.model,
        stakeholder=stakeholder["id"],
        scope=evidence.get("scope", ""),
        selected_lsoa=(evidence.get("selected_lsoa") or {}).get("id"),
        current_map=evidence.get("current_map_view", ""),
        evidence=evidence,
        user_question=user_question,
        prompt_version=SYSTEM_PROMPT_VERSION,
    )
    if not force:
        cached = cache_get(key)
        if cached is not None:
            return cached
    response = provider.generate(
        GEOSMILE_SYSTEM_PROMPT,
        evidence,
        stakeholder,
        user_question,
    )
    if response.ok:
        cache_put(key, response)
    return response


def _show_response(response: LLMResponse, heading: str) -> None:
    st.markdown(f"**{heading}**")
    if not response.ok:
        st.warning(response.error or "Explanation could not be generated.")
        return
    st.markdown(response.text)
    st.caption(
        f"{response.provider} · {response.model} · {response.timestamp} · "
        f"prompt {response.prompt_version or SYSTEM_PROMPT_VERSION}"
    )
    if response.usage:
        with st.expander("Diagnostics"):
            st.json(response.usage)


def render_explanation_panel(
    bundle: HullBundle,
    *,
    stakeholder_id: str,
    provider_choice: str,
    scope: str,
    current_map_view: str,
    selected_lsoa: str | None,
) -> None:
    st.subheader("LLM stakeholder explanation")
    st.caption(
        "The models explain the structured evidence package. They do not "
        "recompute GeoSMILE or invent spatial patterns from the map."
    )

    if scope == "lsoa" and not selected_lsoa:
        st.info("Select an LSOA on the map before generating a local explanation.")

    col_a, col_b, col_c = st.columns([1, 1, 2])
    with col_a:
        generate = st.button("Generate explanation", type="primary")
    with col_b:
        regenerate = st.button("Regenerate")
    follow_up = st.text_input("Ask about this result...", value="", placeholder="Optional follow-up")

    evidence = build_evidence(
        bundle,
        stakeholder_id=stakeholder_id,
        current_map_view=current_map_view,
        scope=scope,
        selected_lsoa=selected_lsoa,
        user_question=follow_up.strip() or None,
    )
    evidence["local_attribution_patterns"] = build_local_attribution_evidence(
        bundle.local_features,
        bundle.global_features,
        bundle.geometry,
        tuple(bundle.feature_names),
        selected_lsoa if scope == "lsoa" else None,
    )
    with st.expander("Evidence package sent to the LLM"):
        st.json(evidence)

    if not (generate or regenerate):
        previous = st.session_state.get("last_explanations")
        if previous:
            _render_result(previous, provider_choice)
        return

    if scope == "lsoa" and not selected_lsoa:
        st.warning("Select an LSOA first.")
        return

    stakeholder = {"id": stakeholder_id, "label": STAKEHOLDERS[stakeholder_id]}
    results: dict[str, LLMResponse] = {}
    for provider in _providers_for(provider_choice):
        results[provider.name] = _generate(
            provider,
            evidence,
            stakeholder,
            follow_up.strip() or None,
            force=regenerate,
        )
    st.session_state["last_explanations"] = results
    st.session_state["last_evidence"] = evidence
    _render_result(results, provider_choice)


def _render_result(results: dict[str, LLMResponse], provider_choice: str) -> None:
    name = "anthropic" if provider_choice == "anthropic" else "openai"
    heading = PROVIDERS[name] + " explanation"
    if name in results:
        _show_response(results[name], heading)


def _generate_all_stakeholders(
    bundle: HullBundle,
    *,
    current_map_view: str,
    scope: str,
    selected_lsoa: str | None,
    user_question: str | None,
    force: bool,
) -> dict[str, LLMResponse]:
    """Generate one narrative per stakeholder, all via OpenAI, for the same evidence context."""
    provider = OpenAIProvider()
    local_patterns = build_local_attribution_evidence(
        bundle.local_features,
        bundle.global_features,
        bundle.geometry,
        tuple(bundle.feature_names),
        selected_lsoa if scope == "lsoa" else None,
    )
    results: dict[str, LLMResponse] = {}
    for stakeholder_id in STAKEHOLDERS:
        evidence = build_evidence(
            bundle,
            stakeholder_id=stakeholder_id,
            current_map_view=current_map_view,
            scope=scope,
            selected_lsoa=selected_lsoa,
            user_question=user_question,
        )
        evidence["local_attribution_patterns"] = local_patterns
        stakeholder = {"id": stakeholder_id, "label": STAKEHOLDERS[stakeholder_id]}
        results[stakeholder_id] = _generate(
            provider, evidence, stakeholder, user_question, force=force
        )
    return results


def _narrative_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def _render_stakeholder_table(results: dict[str, LLMResponse]) -> None:
    rows = []
    for stakeholder_id, label in STAKEHOLDERS.items():
        response = results.get(stakeholder_id)
        if response is None:
            continue
        if response.ok:
            body = _narrative_html(response.text)
            meta = f"{response.model} &middot; {html.escape(response.timestamp)}"
        else:
            body = (
                '<span style="color:#d92d20;">'
                f'{html.escape(response.error or "Explanation could not be generated.")}'
                "</span>"
            )
            meta = html.escape(response.model)
        rows.append(
            f"""<tr>
<td style="padding:10px; border-bottom:1px solid rgba(128,128,128,0.25); vertical-align:top; width:20%;">
<strong>{html.escape(label)}</strong><br>
<span style="opacity:0.65; font-size:0.78rem;">{html.escape(STAKEHOLDER_HELP[stakeholder_id])}</span>
</td>
<td style="padding:10px; border-bottom:1px solid rgba(128,128,128,0.25); vertical-align:top; line-height:1.5;">
{body}<br><span style="opacity:0.55; font-size:0.72rem;">{meta}</span>
</td>
</tr>"""
        )
    table_html = f"""<table style="width:100%; border-collapse:collapse; font-size:0.92rem;">
<thead>
<tr>
<th style="text-align:left; padding:8px 10px; border-bottom:2px solid rgba(128,128,128,0.4);">Stakeholder</th>
<th style="text-align:left; padding:8px 10px; border-bottom:2px solid rgba(128,128,128,0.4);">Narrative (OpenAI)</th>
</tr>
</thead>
<tbody>
{"".join(rows)}
</tbody>
</table>"""
    st.markdown(table_html, unsafe_allow_html=True)


def render_stakeholder_table_section(
    bundle: HullBundle,
    *,
    scope: str,
    current_map_view: str,
    selected_lsoa: str | None,
) -> None:
    st.subheader("Stakeholder narrative comparison (OpenAI)")
    st.caption(
        "One short narrative per stakeholder persona for the current scope, map view, "
        "and LSOA selection — same evidence package, five audiences. Generated with OpenAI."
    )

    col_a, col_b = st.columns([1, 1])
    with col_a:
        generate = st.button("Generate stakeholder table", type="primary", key="gen_table")
    with col_b:
        regenerate = st.button("Regenerate table", key="regen_table")
    follow_up = st.text_input(
        "Ask about this result...",
        value="",
        placeholder="Optional follow-up (applied to all five stakeholders)",
        key="table_follow_up",
    )

    if scope == "lsoa" and not selected_lsoa:
        st.info("Select an LSOA on the map before generating a local comparison table.")

    if not (generate or regenerate):
        previous = st.session_state.get("stakeholder_table")
        if previous:
            _render_stakeholder_table(previous)
        return

    if scope == "lsoa" and not selected_lsoa:
        st.warning("Select an LSOA first.")
        return

    with st.spinner("Generating narratives for all five stakeholders…"):
        results = _generate_all_stakeholders(
            bundle,
            current_map_view=current_map_view,
            scope=scope,
            selected_lsoa=selected_lsoa,
            user_question=follow_up.strip() or None,
            force=regenerate,
        )
    st.session_state["stakeholder_table"] = results
    _render_stakeholder_table(results)


def stakeholder_selector() -> str:
    choice = st.selectbox(
        "Explain for",
        list(STAKEHOLDERS.keys()),
        format_func=lambda k: STAKEHOLDERS[k],
    )
    st.caption(STAKEHOLDER_HELP[choice])
    return choice
