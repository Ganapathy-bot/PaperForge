"""
PaperForge GUI — Streamlit front-end for the multi-agent journal paper forge.

Run:
    streamlit run gui_app.py
"""

from __future__ import annotations

import traceback
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

_ = load_dotenv(override=True)

from agent import Agent, Swarm
from journal_paper_multi_agent import (
    JOURNAL_PROFILES,
    ORCH_M,
    ORCH_P,
    architect,
    critic,
    export_paper,
    iter_display_events,
    orchestrator,
    reset_workspace,
    scholar,
    scout,
    scribe,
    show_team,
    workspace,
)
from llm_providers import is_live_key, list_providers, live_providers, provider_banner


# ═══════════════════════════════════════════════════════════════════════════
# Page config + styling
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PaperForge",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', system-ui, sans-serif;
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Header */
    .pf-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 45%, #0e7490 100%);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        color: #f8fafc;
        margin-bottom: 1rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
        box-shadow: 0 10px 40px rgba(15, 23, 42, 0.25);
    }
    .pf-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .pf-hero p {
        margin: 0.35rem 0 0 0;
        opacity: 0.88;
        font-size: 0.95rem;
    }
    .pf-badge {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.18);
        border-radius: 999px;
        padding: 0.15rem 0.65rem;
        font-size: 0.75rem;
        margin-right: 0.4rem;
        margin-top: 0.55rem;
    }

    /* Pipeline chips */
    .pf-pipeline {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin: 0.5rem 0 0.75rem 0;
    }
    .pf-step {
        font-size: 0.78rem;
        padding: 0.28rem 0.6rem;
        border-radius: 999px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #475569;
    }
    .pf-step.done {
        background: #ecfdf5;
        border-color: #6ee7b7;
        color: #065f46;
        font-weight: 600;
    }
    .pf-step.active {
        background: #eff6ff;
        border-color: #93c5fd;
        color: #1d4ed8;
        font-weight: 600;
    }

    /* Chat bubbles extras */
    .pf-meta {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        opacity: 0.7;
        margin-bottom: 0.2rem;
    }
    .pf-handoff {
        background: #faf5ff;
        border-left: 3px solid #a855f7;
        padding: 0.5rem 0.75rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        color: #6b21a8;
        margin: 0.35rem 0;
    }
    .pf-system {
        background: #fffbeb;
        border-left: 3px solid #f59e0b;
        padding: 0.5rem 0.75rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.85rem;
        color: #92400e;
        margin: 0.35rem 0;
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        white-space: pre-wrap;
        word-break: break-word;
    }
    .pf-live {
        color: #059669;
        font-weight: 600;
    }
    .pf-dead {
        color: #dc2626;
        font-weight: 600;
    }
    .stChatMessage {
        border-radius: 12px;
    }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
    }
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# Session state
# ═══════════════════════════════════════════════════════════════════════════

WELCOME = (
    "Welcome to the forge. I conduct a crew of specialist agents across "
    "OpenAI, Groq, Gemini, and OpenRouter.\n\n"
    "Tell me your **research topic**. Optionally paste **prior notes/writing** "
    "and a target style (`imrad` / `ieee` / `nature` / `elsevier` / `acl`)."
)


def _init_state() -> None:
    if "swarm" not in st.session_state:
        st.session_state.swarm = Swarm(default_provider=ORCH_P)
    if "active_agent" not in st.session_state:
        st.session_state.active_agent = orchestrator
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages: List[Dict[str, Any]] = []
    if "ui_events" not in st.session_state:
        st.session_state.ui_events: List[Dict[str, Any]] = [
            {
                "role": "assistant",
                "kind": "assistant",
                "sender": "Orchestrator",
                "tag": "ORCHESTRATOR",
                "content": WELCOME,
            }
        ]
    if "busy" not in st.session_state:
        st.session_state.busy = False
    if "last_error" not in st.session_state:
        st.session_state.last_error = ""


def _new_paper() -> None:
    reset_workspace()
    st.session_state.swarm = Swarm(default_provider=ORCH_P)
    st.session_state.active_agent = orchestrator
    st.session_state.agent_messages = []
    st.session_state.ui_events = [
        {
            "role": "assistant",
            "kind": "assistant",
            "sender": "Orchestrator",
            "tag": "ORCHESTRATOR",
            "content": WELCOME,
        }
    ]
    st.session_state.busy = False
    st.session_state.last_error = ""


_init_state()


# ═══════════════════════════════════════════════════════════════════════════
# Agent turn
# ═══════════════════════════════════════════════════════════════════════════

def _run_user_turn(user_text: str) -> None:
    st.session_state.ui_events.append(
        {"role": "user", "kind": "user", "content": user_text}
    )
    st.session_state.agent_messages.append({"role": "user", "content": user_text})
    st.session_state.last_error = ""

    try:
        response = st.session_state.swarm.run(
            agent=st.session_state.active_agent,
            messages=st.session_state.agent_messages,
        )
        for event in iter_display_events(response.messages):
            st.session_state.ui_events.append({"role": "assistant", **event})
        st.session_state.agent_messages.extend(response.messages)
        if response.agent is not None:
            st.session_state.active_agent = response.agent
    except Exception as e:
        st.session_state.last_error = f"{e}\n\n{traceback.format_exc()}"
        st.session_state.ui_events.append(
            {
                "role": "assistant",
                "kind": "assistant",
                "sender": "System",
                "tag": "SPECIALIST",
                "content": f"Something went wrong: `{e}`\n\nCheck API keys in `.env`.",
            }
        )


def _handle_command(cmd: str) -> bool:
    """Handle local GUI commands. Returns True if consumed."""
    low = cmd.strip().lower()
    if low in {"status"}:
        st.session_state.ui_events.append(
            {
                "role": "assistant",
                "kind": "system",
                "tool_name": "status",
                "content": workspace.context_for_agents(),
            }
        )
        return True
    if low in {"team"}:
        st.session_state.ui_events.append(
            {
                "role": "assistant",
                "kind": "system",
                "tool_name": "show_team",
                "content": show_team(),
            }
        )
        return True
    if low in {"export"}:
        path = export_paper("gui_export")
        st.session_state.ui_events.append(
            {
                "role": "assistant",
                "kind": "system",
                "tool_name": "export_paper",
                "content": path,
            }
        )
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

def _pipeline_html() -> str:
    s = workspace.status_dict()
    steps = [
        ("Topic", bool(workspace.research_topic), s["pipeline_stage"] in {"intake", "topic_set"}),
        ("Interview", len(workspace.interview_qa) >= 3, s["pipeline_stage"] == "interviewing"),
        ("Brief", bool(workspace.research_summary), s["pipeline_stage"] == "summarizing"),
        ("Outline", bool(workspace.outline), s["pipeline_stage"] == "outlining"),
        ("Draft", len(workspace.sections) > 0, s["pipeline_stage"] == "drafting"),
        ("Review", bool(workspace.editor_notes), s["pipeline_stage"] in {"reviewing", "reviewed"}),
    ]
    chips = []
    for name, done, active in steps:
        cls = "pf-step"
        if done:
            cls += " done"
        elif active:
            cls += " active"
        prefix = "✓ " if done else ""
        chips.append(f'<span class="{cls}">{prefix}{name}</span>')
    return f'<div class="pf-pipeline">{"".join(chips)}</div>'


with st.sidebar:
    st.markdown("### ⚒️ Controls")
    if st.button("🆕 New paper", use_container_width=True):
        _new_paper()
        st.rerun()

    if st.button("💾 Export manuscript", use_container_width=True):
        path = export_paper("gui_export")
        st.success(path)

    st.divider()
    st.markdown("### Pipeline")
    st.markdown(_pipeline_html(), unsafe_allow_html=True)

    agent: Agent = st.session_state.active_agent
    active_label = (
        workspace.active_specialist
        if workspace.active_specialist
        else f"{agent.name} (orchestrator)"
    )
    st.markdown(f"**Active agent:** `{active_label}`")
    st.caption(f"{agent.provider} / {agent.model}")
    st.caption(f"Stage: `{workspace.pipeline_stage}`")

    st.divider()
    st.markdown("### Quick setup")
    topic = st.text_input(
        "Research topic",
        value=workspace.research_topic,
        placeholder="e.g. Federated learning for multi-hospital imaging",
    )
    profile = st.selectbox(
        "Journal profile",
        options=list(JOURNAL_PROFILES.keys()),
        index=list(JOURNAL_PROFILES.keys()).index(workspace.target_journal_profile)
        if workspace.target_journal_profile in JOURNAL_PROFILES
        else 0,
        help=JOURNAL_PROFILES.get(workspace.target_journal_profile, ""),
    )
    audience = st.text_input(
        "Audience",
        value=workspace.audience,
        placeholder="e.g. clinical ML researchers",
    )
    prior = st.text_area(
        "Prior writing / notes",
        value=workspace.prior_writing,
        height=120,
        placeholder="Paste related draft or notes…",
    )

    if st.button("Apply setup to workspace", use_container_width=True, type="primary"):
        if topic.strip():
            workspace.research_topic = topic.strip()
            workspace.pipeline_stage = "topic_set"
        workspace.target_journal_profile = profile
        if audience.strip():
            workspace.audience = audience.strip()
        if prior.strip():
            workspace.prior_writing = prior.strip()
        st.success("Workspace updated.")
        st.rerun()

    st.divider()
    st.markdown("### LLM providers")
    live = set(live_providers())
    for p in ("openrouter", "groq", "openai", "gemini"):
        mark = "● live" if p in live else "○ missing"
        cls = "pf-live" if p in live else "pf-dead"
        st.markdown(f'<span class="{cls}">{mark}</span> **{p}**', unsafe_allow_html=True)
    with st.expander("Full provider report"):
        st.code(list_providers() + "\n\n" + provider_banner())

    st.divider()
    with st.expander("Agent cast"):
        st.code(show_team())

    st.caption("Commands in chat: `status` · `team` · `export`")


# ═══════════════════════════════════════════════════════════════════════════
# Main layout
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    f"""
<div class="pf-hero">
  <h1>PaperForge</h1>
  <p>Multi-agent journal paper forge — orchestrator + specialist crew</p>
  <span class="pf-badge">Orchestrator · {ORCH_P}/{ORCH_M}</span>
  <span class="pf-badge">Stage · {workspace.pipeline_stage}</span>
  <span class="pf-badge">Sections · {len(workspace.sections)}</span>
</div>
""",
    unsafe_allow_html=True,
)

if not live_providers():
    st.warning(
        "No live API keys detected. Add real keys to `.env` "
        "(OPENAI_API_KEY, GROQ_API_KEY, GEMINI_API_KEY, and/or OPENROUTER_API_KEY)."
    )

if st.session_state.last_error:
    with st.expander("Last error details", expanded=False):
        st.code(st.session_state.last_error)

tab_chat, tab_draft, tab_workspace = st.tabs(
    ["💬 Chat", "📄 Manuscript", "🗂 Workspace"]
)

# ── Chat ──────────────────────────────────────────────────────────────────
with tab_chat:
    chat_box = st.container(height=520)
    with chat_box:
        for event in st.session_state.ui_events:
            kind = event.get("kind")
            if kind == "user":
                with st.chat_message("user"):
                    st.markdown(event["content"])
            elif kind == "assistant":
                avatar = "🎯" if event.get("tag") == "ORCHESTRATOR" else "🤖"
                with st.chat_message("assistant", avatar=avatar):
                    st.markdown(
                        f'<div class="pf-meta">[{event.get("tag", "AGENT")}] '
                        f'{event.get("sender", "Agent")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(event.get("content") or "")
            elif kind == "handoff":
                with st.chat_message("assistant", avatar="⚡"):
                    st.markdown(
                        f'<div class="pf-handoff">Handoff → <code>{event.get("tool_name")}</code></div>',
                        unsafe_allow_html=True,
                    )
            elif kind == "system":
                with st.chat_message("assistant", avatar="⚙"):
                    st.markdown(
                        f'<div class="pf-system">{event.get("content") or ""}</div>',
                        unsafe_allow_html=True,
                    )

    prompt = st.chat_input(
        "Message the forge… (topic, answers, 'write the intro', 'export', …)"
    )
    if prompt:
        if _handle_command(prompt):
            st.rerun()
        else:
            with st.spinner(
                f"Running {st.session_state.active_agent.name} "
                f"({st.session_state.active_agent.provider}/"
                f"{st.session_state.active_agent.model})…"
            ):
                _run_user_turn(prompt)
            st.rerun()

# ── Draft ─────────────────────────────────────────────────────────────────
with tab_draft:
    col_a, col_b = st.columns([3, 1])
    with col_b:
        if st.button("Refresh draft", use_container_width=True):
            workspace.assemble_full_draft()
        if st.button("Export to paper_output/", use_container_width=True):
            path = export_paper("gui_export")
            st.success(path)
    with col_a:
        st.caption("Assembled from workspace sections + brief + claims.")
    draft = workspace.assemble_full_draft() if (
        workspace.sections or workspace.research_summary or workspace.outline
    ) else ""
    if draft.strip():
        st.markdown(draft)
        if workspace.editor_notes:
            st.divider()
            st.subheader("Editorial review")
            st.markdown(workspace.editor_notes)
        st.download_button(
            "Download markdown",
            data=(draft + (f"\n\n---\n## Editorial Review\n{workspace.editor_notes}\n" if workspace.editor_notes else "")),
            file_name=f"{(workspace.research_topic or 'paper')[:40].replace(' ', '_')}.md",
            mime="text/markdown",
        )
    else:
        st.info("No draft content yet. Chat with the forge to build the paper.")

# ── Workspace ─────────────────────────────────────────────────────────────
with tab_workspace:
    st.markdown(_pipeline_html(), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Status")
        st.json(workspace.status_dict())
        st.subheader("Contribution claims")
        st.markdown(workspace.contribution_claims or "_None yet_")
        st.subheader("Outline")
        st.markdown(workspace.outline or "_None yet_")
    with c2:
        st.subheader("Research brief")
        st.markdown(workspace.research_summary or "_None yet_")
        st.subheader("Interview Q&A")
        if workspace.interview_qa:
            for i, qa in enumerate(workspace.interview_qa, 1):
                st.markdown(f"**Q{i}.** {qa.get('question', '')}")
                st.markdown(f"*A{i}.* {qa.get('answer', '')}")
        else:
            st.caption("No interview answers yet.")
        st.subheader("Sections")
        if workspace.sections:
            for title, body in workspace.sections.items():
                author = workspace.section_authors.get(title, "")
                with st.expander(f"{title}" + (f" · {author}" if author else "")):
                    st.markdown(body)
        else:
            st.caption("No sections drafted yet.")
        if workspace.revision_log:
            st.subheader("Revision log")
            for line in workspace.revision_log[-20:]:
                st.markdown(f"- {line}")
