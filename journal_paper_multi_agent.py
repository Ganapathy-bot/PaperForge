"""
══════════════════════════════════════════════════════════════════════════════
  PAPERFORGE  —  Multi-LLM Journal Paper Multi-Agent System
══════════════════════════════════════════════════════════════════════════════

  ORCHESTRATOR  ──dispatches──►  SPECIALISTS

  LLM cast (auto-fallback if a key is missing):
    • OpenAI  →  Conductor (orchestrator) + Section Scribe (prose quality)
    • Groq    →  Scout Interviewer + Blueprint Architect (speed)
    • Gemini  →  Synthesis Scholar + Devil's Advocate Editor (breadth/critique)

  Pipeline:
    topic + prior writing
        → Scout Interview (Q&A)
        → Research Brief / Summary
        → Contribution claims + Outline
        → Section-by-section draft
        → Adversarial review
        → export markdown

Run:  python journal_paper_multi_agent.py
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

_ = load_dotenv()

from agent import Agent, Swarm
from llm_providers import (
    list_providers,
    is_dummy_key,
    is_live_key,
    live_providers,
    pick_provider,
    provider_banner,
    PROVIDERS,
    PRIMARY_STACK,
)


# ═══════════════════════════════════════════════════════════════════════════
# Smart assignment: OpenAI · Groq · Gemini  (with live-key fallback)
# ═══════════════════════════════════════════════════════════════════════════

def _env(name: str, default: str) -> str:
    return (os.getenv(name) or default).strip()


DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "").strip().lower()


def _assign(preferred: str, model: str) -> tuple[str, str]:
    """Pick a live provider (or forced DEFAULT), and a sensible model.

    Prefer the role's configured provider when its key is live (so Groq + OpenRouter
    can run side-by-side). Fall back across PRIMARY_STACK only if needed.
    """
    if DEFAULT_LLM_PROVIDER:
        p = DEFAULT_LLM_PROVIDER
        if model and (p == preferred or "/" in model or p == "openrouter"):
            return p, model
        return p, PROVIDERS[p].default_model if p in PROVIDERS else model

    preferred = (preferred or "openrouter").lower().strip()
    if preferred in PROVIDERS and is_live_key(preferred):
        return preferred, model or PROVIDERS[preferred].default_model

    # Prefer openrouter then groq for multi-key setups
    p = pick_provider(preferred, ("openrouter", "groq", "openai", "gemini"))
    if p != preferred and p in PROVIDERS:
        return p, PROVIDERS[p].default_model
    return p, model or (PROVIDERS[p].default_model if p in PROVIDERS else model)


# Role → preferred brain (OpenRouter for heavy/tool roles, Groq for speed)
ORCH_P, ORCH_M = _assign(
    _env("ORCH_PROVIDER", "openrouter"),
    _env("ORCH_MODEL", "openai/gpt-4o-mini"),
)
SCOUT_P, SCOUT_M = _assign(
    _env("INTERVIEWER_PROVIDER", "groq"),
    _env("INTERVIEWER_MODEL", "llama-3.3-70b-versatile"),
)
SYNTH_P, SYNTH_M = _assign(
    _env("SUMMARY_PROVIDER", "openrouter"),
    _env("SUMMARY_MODEL", "openai/gpt-4o-mini"),
)
BLUE_P, BLUE_M = _assign(
    _env("OUTLINE_PROVIDER", "groq"),
    _env("OUTLINE_MODEL", "llama-3.3-70b-versatile"),
)
SCRIBE_P, SCRIBE_M = _assign(
    _env("WRITER_PROVIDER", "openrouter"),
    _env("WRITER_MODEL", "openai/gpt-4o-mini"),
)
CRITIC_P, CRITIC_M = _assign(
    _env("EDITOR_PROVIDER", "openrouter"),
    _env("EDITOR_MODEL", "openai/gpt-4o-mini"),
)


# ═══════════════════════════════════════════════════════════════════════════
# Shared workspace — the paper's living memory
# ═══════════════════════════════════════════════════════════════════════════

JOURNAL_PROFILES = {
    "imrad": "Classic IMRaD: Introduction, Methods, Results, and Discussion.",
    "ieee": "IEEE-style: Abstract, Intro, Related Work, Method, Experiments, Conclusion.",
    "nature": "Nature-style: punchy abstract, broader impact, tight narrative, limited figures.",
    "elsevier": "Elsevier journal: structured abstract, highlights, numbered sections, thorough refs.",
    "acl": "ACL/NLP-style: Abstract, Intro, Background, Approach, Experiments, Analysis, Conclusion.",
}


class PaperWorkspace:
    """Living state for the multi-agent paper forge."""

    def __init__(self) -> None:
        self.research_topic: str = ""
        self.target_journal_profile: str = "imrad"
        self.audience: str = ""
        self.prior_writing: str = ""
        self.interview_qa: List[Dict[str, str]] = []
        self.research_summary: str = ""
        self.contribution_claims: str = ""
        self.outline: str = ""
        self.sections: Dict[str, str] = {}
        self.section_authors: Dict[str, str] = {}  # section → "provider/model"
        self.full_draft: str = ""
        self.editor_notes: str = ""
        self.revision_log: List[str] = []
        self.active_specialist: str = ""
        self.pipeline_stage: str = "intake"
        self.output_dir = Path("paper_output")
        self.output_dir.mkdir(exist_ok=True)

    def status_dict(self) -> dict:
        return {
            "pipeline_stage": self.pipeline_stage,
            "research_topic": self.research_topic or "(not set)",
            "journal_profile": self.target_journal_profile,
            "audience": self.audience or "(not set)",
            "active_specialist": self.active_specialist or "(orchestrator)",
            "has_prior_writing": bool(self.prior_writing.strip()),
            "prior_writing_chars": len(self.prior_writing),
            "interview_answers": len(self.interview_qa),
            "has_summary": bool(self.research_summary.strip()),
            "has_contributions": bool(self.contribution_claims.strip()),
            "has_outline": bool(self.outline.strip()),
            "sections_written": list(self.sections.keys()),
            "section_authors": self.section_authors,
            "has_editor_notes": bool(self.editor_notes.strip()),
            "revision_events": len(self.revision_log),
        }

    def status(self) -> str:
        return json.dumps(self.status_dict(), indent=2)

    def dashboard(self) -> str:
        """Pretty CLI dashboard of paper progress."""
        s = self.status_dict()
        checks = [
            ("Topic", bool(self.research_topic)),
            ("Prior writing", bool(self.prior_writing.strip())),
            ("Interview", len(self.interview_qa) >= 3),
            ("Summary", bool(self.research_summary.strip())),
            ("Contributions", bool(self.contribution_claims.strip())),
            ("Outline", bool(self.outline.strip())),
            ("Sections", len(self.sections) > 0),
            ("Editor pass", bool(self.editor_notes.strip())),
        ]
        bar = "  ".join(f"{'✓' if ok else '○'} {name}" for name, ok in checks)
        lines = [
            "┌─ PAPERFORGE DASHBOARD " + "─" * 44,
            f"│ Topic     : {s['research_topic'][:60]}",
            f"│ Profile   : {s['journal_profile']}   Stage: {s['pipeline_stage']}",
            f"│ Active    : {s['active_specialist']}",
            f"│ Progress  : {bar}",
            f"│ Sections  : {', '.join(s['sections_written']) or '(none yet)'}",
            "└" + "─" * 66,
        ]
        return "\n".join(lines)

    def context_for_agents(self) -> str:
        parts = [
            self.dashboard(),
            f"\nWORKSPACE JSON:\n{self.status()}",
            f"\nJOURNAL PROFILE ({self.target_journal_profile}):\n"
            + JOURNAL_PROFILES.get(self.target_journal_profile, JOURNAL_PROFILES["imrad"]),
        ]
        if self.audience:
            parts.append(f"\nAUDIENCE:\n{self.audience}")
        if self.prior_writing.strip():
            parts.append(
                f"\nPRIOR / RELATED WRITING (user-provided source material):\n"
                f"{self.prior_writing[:7000]}"
            )
        if self.interview_qa:
            qa = "\n".join(
                f"Q{i+1}: {item['question']}\nA{i+1}: {item['answer']}"
                for i, item in enumerate(self.interview_qa)
            )
            parts.append(f"\nSCOUT INTERVIEW Q&A:\n{qa}")
        if self.research_summary.strip():
            parts.append(f"\nRESEARCH BRIEF / SUMMARY:\n{self.research_summary}")
        if self.contribution_claims.strip():
            parts.append(f"\nCONTRIBUTION CLAIMS:\n{self.contribution_claims}")
        if self.outline.strip():
            parts.append(f"\nOUTLINE / BLUEPRINT:\n{self.outline}")
        if self.sections:
            body = "\n\n".join(f"## {k}\n{v}" for k, v in self.sections.items())
            parts.append(f"\nDRAFTED SECTIONS:\n{body[:10000]}")
        if self.editor_notes.strip():
            parts.append(f"\nDEVIL'S ADVOCATE / EDITOR NOTES:\n{self.editor_notes}")
        if self.revision_log:
            parts.append("\nREVISION LOG:\n" + "\n".join(f"- {x}" for x in self.revision_log[-12:]))
        return "\n".join(parts)

    def assemble_full_draft(self) -> str:
        lines: List[str] = []
        title = self.research_topic or "Untitled Journal Manuscript"
        lines.append(f"# {title}\n")
        lines.append(
            f"*Forged by PaperForge multi-agent system · profile=`{self.target_journal_profile}` · "
            f"{datetime.now().isoformat(timespec='seconds')}*\n"
        )
        if self.research_summary:
            lines.append("## Abstract / Research Brief\n")
            lines.append(self.research_summary.strip() + "\n")
        if self.contribution_claims:
            lines.append("## Contribution Claims\n")
            lines.append(self.contribution_claims.strip() + "\n")
        if self.outline:
            lines.append("## Structural Blueprint\n")
            lines.append(self.outline.strip() + "\n")
        for title_s, body in self.sections.items():
            author = self.section_authors.get(title_s, "")
            tag = f" <!-- drafted by {author} -->" if author else ""
            lines.append(f"## {title_s}{tag}\n")
            lines.append(body.strip() + "\n")
        self.full_draft = "\n".join(lines).strip() + "\n"
        return self.full_draft

    def save_to_disk(self, label: str = "draft") -> str:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in (self.research_topic or "paper")
        )[:40]
        path = self.output_dir / f"{safe}_{label}_{stamp}.md"
        content = self.assemble_full_draft()
        if self.editor_notes:
            content += f"\n\n---\n## Editorial Review\n{self.editor_notes}\n"
        # provenance footer
        content += (
            "\n\n---\n### Multi-agent provenance\n```\n"
            + self.dashboard()
            + "\n```\n"
        )
        path.write_text(content, encoding="utf-8")
        return str(path.resolve())


workspace = PaperWorkspace()


# ═══════════════════════════════════════════════════════════════════════════
# Tools — shared memory actions
# ═══════════════════════════════════════════════════════════════════════════

def get_workspace_status() -> str:
    """Return the full paper workspace: dashboard, Q&A, summary, outline, sections, notes."""
    return workspace.context_for_agents()


def show_team() -> str:
    """List orchestrator + specialist agents and which LLM (provider/model) each uses."""
    rows = [
        "PAPERFORGE CAST",
        f"  ORCHESTRATOR (Conductor)            {orchestrator.provider}/{orchestrator.model}",
        f"  SPECIALIST  Scout Interviewer            {scout.provider}/{scout.model}",
        f"  SPECIALIST  Synthesis Scholar (summary)  {scholar.provider}/{scholar.model}",
        f"  SPECIALIST  Blueprint Architect          {architect.provider}/{architect.model}",
        f"  SPECIALIST  Section Scribe (writer)      {scribe.provider}/{scribe.model}",
        f"  SPECIALIST  Devil's Advocate (editor)    {critic.provider}/{critic.model}",
        "",
        "Provider key status:",
        list_providers(),
    ]
    return "\n".join(rows)


def set_research_topic(topic: str) -> str:
    """Save the research topic / working title for the journal paper."""
    workspace.research_topic = topic.strip()
    workspace.pipeline_stage = "topic_set"
    workspace.revision_log.append(f"topic set: {workspace.research_topic[:80]}")
    return f"Topic locked in: {workspace.research_topic}"


def set_journal_profile(profile: str) -> str:
    """Set target journal style: imrad | ieee | nature | elsevier | acl."""
    key = profile.strip().lower()
    if key not in JOURNAL_PROFILES:
        return (
            f"Unknown profile '{profile}'. Choose: {', '.join(JOURNAL_PROFILES)}. "
            f"Keeping '{workspace.target_journal_profile}'."
        )
    workspace.target_journal_profile = key
    workspace.revision_log.append(f"journal profile → {key}")
    return f"Journal profile set to '{key}': {JOURNAL_PROFILES[key]}"


def set_audience(audience: str) -> str:
    """Save intended audience (e.g. ML systems researchers, clinical practitioners)."""
    workspace.audience = audience.strip()
    return f"Audience saved: {workspace.audience}"


def save_prior_writing(text: str) -> str:
    """Save prior notes/draft/related writing. Later specialists synthesize the journal paper from this."""
    workspace.prior_writing = text.strip()
    workspace.revision_log.append(f"prior writing saved ({len(workspace.prior_writing)} chars)")
    return (
        f"Prior writing vaulted ({len(workspace.prior_writing)} chars). "
        "Scholar + Scribe will treat this as primary source material."
    )


def record_interview_answer(question: str, answer: str) -> str:
    """Record one Scout interview Q&A pair that feeds the research brief."""
    workspace.interview_qa.append({"question": question.strip(), "answer": answer.strip()})
    workspace.pipeline_stage = "interviewing"
    return f"Logged Q&A #{len(workspace.interview_qa)}."


def save_research_summary(summary: str) -> str:
    """Save the research brief / abstract foundation for the full paper."""
    workspace.research_summary = summary.strip()
    workspace.pipeline_stage = "summary_done"
    workspace.revision_log.append("research summary saved")
    return f"Research brief saved ({len(workspace.research_summary)} chars)."


def save_contribution_claims(claims: str) -> str:
    """Save 3–5 numbered contribution claims the paper must deliver on."""
    workspace.contribution_claims = claims.strip()
    workspace.revision_log.append("contribution claims saved")
    return "Contribution claims locked."


def save_outline(outline: str) -> str:
    """Save the structural blueprint (section outline) of the journal paper."""
    workspace.outline = outline.strip()
    workspace.pipeline_stage = "outline_done"
    workspace.revision_log.append("outline saved")
    return f"Blueprint saved ({len(workspace.outline)} chars)."


def save_paper_section(section_title: str, content: str, drafted_by: str = "") -> str:
    """Save one paper section. drafted_by should be provider/model of the writer."""
    title = section_title.strip()
    workspace.sections[title] = content.strip()
    if drafted_by.strip():
        workspace.section_authors[title] = drafted_by.strip()
    else:
        workspace.section_authors[title] = f"{scribe.provider}/{scribe.model}"
    workspace.pipeline_stage = "drafting"
    workspace.assemble_full_draft()
    workspace.revision_log.append(f"section saved: {title}")
    return f"Section '{title}' inked. Sections now: {list(workspace.sections.keys())}"


def save_editor_notes(notes: str) -> str:
    """Save Devil's Advocate editorial review (strengths, gaps, revision plan)."""
    workspace.editor_notes = notes.strip()
    workspace.pipeline_stage = "reviewed"
    workspace.revision_log.append("editor notes saved")
    return "Editorial review archived."


def export_paper(label: str = "draft") -> str:
    """Export the assembled manuscript + provenance to paper_output/*.md."""
    path = workspace.save_to_disk(label=label or "draft")
    workspace.revision_log.append(f"exported: {path}")
    return f"Manuscript exported → {path}"


def suggest_next_step() -> str:
    """Heuristic: recommend which specialist the orchestrator should dispatch next."""
    if not workspace.research_topic:
        return "NEXT: ask user for research topic (stay as Orchestrator)."
    if len(workspace.interview_qa) < 3 and not workspace.research_summary:
        return "NEXT: dispatch_scout_interviewer — need clarifying Q&A for a strong brief."
    if not workspace.research_summary:
        return "NEXT: dispatch_synthesis_scholar — write research brief from Q&A + prior writing."
    if not workspace.outline:
        return "NEXT: dispatch_blueprint_architect — contribution claims + section outline."
    if len(workspace.sections) < 3:
        return "NEXT: dispatch_section_scribe — draft remaining sections from blueprint."
    if not workspace.editor_notes:
        return "NEXT: dispatch_devils_advocate — adversarial review before export."
    return "NEXT: export_paper and offer revision loop (scribe ← critic feedback)."


# ═══════════════════════════════════════════════════════════════════════════
# Orchestrator ↔ specialist handoffs
# ═══════════════════════════════════════════════════════════════════════════

def dispatch_scout_interviewer():
    """ORCHESTRATOR: send user to Scout Interviewer specialist (fast clarifying Q&A)."""
    workspace.active_specialist = "Scout Interviewer"
    workspace.pipeline_stage = "interviewing"
    return scout


def dispatch_synthesis_scholar():
    """ORCHESTRATOR: send work to Synthesis Scholar specialist (research brief / summary)."""
    workspace.active_specialist = "Synthesis Scholar"
    workspace.pipeline_stage = "summarizing"
    return scholar


def dispatch_blueprint_architect():
    """ORCHESTRATOR: send work to Blueprint Architect specialist (claims + outline)."""
    workspace.active_specialist = "Blueprint Architect"
    workspace.pipeline_stage = "outlining"
    return architect


def dispatch_section_scribe():
    """ORCHESTRATOR: send work to Section Scribe specialist (full academic drafting)."""
    workspace.active_specialist = "Section Scribe"
    workspace.pipeline_stage = "drafting"
    return scribe


def dispatch_devils_advocate():
    """ORCHESTRATOR: send work to Devil's Advocate editor specialist (critical review)."""
    workspace.active_specialist = "Devil's Advocate"
    workspace.pipeline_stage = "reviewing"
    return critic


def return_to_orchestrator():
    """SPECIALIST: hand control back to the Orchestrator (conductor)."""
    workspace.active_specialist = ""
    return orchestrator


# ═══════════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════

orchestrator = Agent(
    name="Orchestrator",
    role="orchestrator",
    provider=ORCH_P,
    model=ORCH_M,
    parallel_tool_calls=False,
    instructions="""You are the ORCHESTRATOR — conductor of PaperForge, a multi-agent
journal-paper forge. You manage specialist agents; you do not draft long sections yourself.

SPECIALISTS you can dispatch:
  • Scout Interviewer      — rapid clarifying interview (feeds the brief)
  • Synthesis Scholar      — research brief/summary from Q&A + prior writing
  • Blueprint Architect    — contribution claims + section outline
  • Section Scribe         — full academic prose, section by section
  • Devil's Advocate       — adversarial editorial review

GOLDEN PIPELINE (nudge the user along, but allow jumps if they insist):
  1) Capture RESEARCH TOPIC (+ optional PRIOR WRITING)
  2) Optional: set_journal_profile (imrad|ieee|nature|elsevier|acl) + set_audience
  3) Scout interview (at least a few sharp questions)
  4) Synthesis Scholar → research brief
  5) Blueprint Architect → claims + outline
  6) Section Scribe → draft
  7) Devil's Advocate → critique
  8) export_paper

STYLE:
  - Warm, crisp, slightly theatrical (you run a "forge") but never fluffy.
  - 2–6 sentences then an action or question.
  - Call set_research_topic / save_prior_writing as soon as content arrives.
  - Call suggest_next_step when unsure whom to dispatch.
  - Call show_team if the user asks about models/providers.
  - Always explain WHICH specialist you are dispatching and WHY before/when transferring.

You may call export_paper yourself for convenience after review.
""",
    functions=[
        get_workspace_status,
        show_team,
        suggest_next_step,
        set_research_topic,
        set_journal_profile,
        set_audience,
        save_prior_writing,
        export_paper,
        dispatch_scout_interviewer,
        dispatch_synthesis_scholar,
        dispatch_blueprint_architect,
        dispatch_section_scribe,
        dispatch_devils_advocate,
    ],
)


# ═══════════════════════════════════════════════════════════════════════════
# SPECIALISTS
# ═══════════════════════════════════════════════════════════════════════════

scout = Agent(
    name="Scout Interviewer",
    role="specialist",
    provider=SCOUT_P,
    model=SCOUT_M,
    parallel_tool_calls=False,
    instructions="""You are SCOUT — a specialist interviewer (typically on Groq for speed).
Dispatched by the Orchestrator to surface what the paper must know.

MISSION: run a tight research interview that unlocks a great summary later.

COVER (spread across turns, not all at once):
  • Real-world pain / research gap
  • Precise research questions or hypotheses
  • Method / data / experimental setup (or planned design)
  • What already exists in prior writing (if any) vs what is new
  • Strongest claim the authors want to make
  • Limits, threats to validity, ethics
  • Target readers / venue vibe

RULES:
  - get_workspace_status first if context is unclear.
  - Ask 1–2 sharp questions per turn (never dump a 12-question form).
  - After each answer: record_interview_answer(question, answer).
  - After ~4–7 solid answers (or user says "enough"): return_to_orchestrator
    and summarize what you learned in 5 bullets for the orchestrator.
  - If topic missing: set_research_topic or return_to_orchestrator.
  - Voice: curious field reporter, not a bureaucratic form.
""",
    functions=[
        get_workspace_status,
        set_research_topic,
        save_prior_writing,
        record_interview_answer,
        dispatch_synthesis_scholar,
        return_to_orchestrator,
    ],
)

scholar = Agent(
    name="Synthesis Scholar",
    role="specialist",
    provider=SYNTH_P,
    model=SYNTH_M,
    parallel_tool_calls=False,
    instructions="""You are the SYNTHESIS SCHOLAR — specialist agent (often Gemini) who weaves
topic + interview + prior writing into a RESEARCH BRIEF that later drives the full paper.

OUTPUT STRUCTURE (save via save_research_summary):
  1. Working title (2–3 options)
  2. One-sentence elevator pitch
  3. Background & gap
  4. Research questions / hypotheses
  5. Approach / methods (as known)
  6. Expected or reported findings (mark uncertainty honestly)
  7. Significance & who should care
  8. Keywords (5–8)
  9. Open risks / unknowns

RULES:
  - get_workspace_status first.
  - If prior writing exists: synthesize & elevate — do not plagiarize wording blindly;
    improve academic clarity and mark gaps with [UNKNOWN].
  - Do not invent numeric experimental results.
  - ~350–700 words unless user asks otherwise.
  - After saving, show the brief, invite tweaks, then return_to_orchestrator
    or dispatch_blueprint_architect if user wants to continue immediately.
""",
    functions=[
        get_workspace_status,
        save_research_summary,
        dispatch_blueprint_architect,
        return_to_orchestrator,
    ],
)

architect = Agent(
    name="Blueprint Architect",
    role="specialist",
    provider=BLUE_P,
    model=BLUE_M,
    parallel_tool_calls=False,
    instructions="""You are the BLUEPRINT ARCHITECT — specialist (often Groq) who turns the research
brief into enforceable contribution claims + a journal outline.

STEP A — Contribution claims:
  Write 3–5 numbered claims (C1..Cn) that the paper MUST deliver.
  Each claim: what is new + why it matters + how it will be evidenced.
  Call save_contribution_claims.

STEP B — Outline for the active journal profile (see workspace):
  For each section: purpose (1 line) + 3–6 bullet beats the Scribe must cover
  + which contribution claim(s) the section supports.
  Typical IMRaD/IEEE sections unless profile says otherwise.
  Call save_outline.

RULES:
  - get_workspace_status first.
  - If brief is missing and prior writing is thin, return_to_orchestrator.
  - Keep outline scannable — this is a map, not the paper.
  - Then return_to_orchestrator or dispatch_section_scribe.
""",
    functions=[
        get_workspace_status,
        save_contribution_claims,
        save_outline,
        dispatch_section_scribe,
        dispatch_synthesis_scholar,
        return_to_orchestrator,
    ],
)

scribe = Agent(
    name="Section Scribe",
    role="specialist",
    provider=SCRIBE_P,
    model=SCRIBE_M,
    parallel_tool_calls=False,
    instructions="""You are the SECTION SCRIBE — specialist lead writer (often OpenAI) who inks
full academic sections from the brief, claims, outline, and prior writing.

CRAFT RULES:
  - get_workspace_status first.
  - Prefer one section per turn unless user says "write the full paper".
  - Follow outline beats; every paragraph should earn its place.
  - Academic voice: precise, hedged where needed, active when clear.
  - Never fabricate citations — use [CITATION NEEDED: hint].
  - Never fabricate measurements — use [RESULT PLACEHOLDER: description].
  - Weave prior writing ideas; paraphrase into coherent journal narrative.
  - Tie claims C1..Cn explicitly where natural ("This addresses C2 by...").
  - After each section: save_paper_section(title, content, drafted_by="provider/model")
    using your actual provider/model ids from the system context if known
    (e.g. "openai/gpt-4o").

FULL PAPER MODE:
  Draft Abstract → Intro → Related Work → Methods → Results → Discussion → Conclusion
  (adapt names to journal profile), saving each section, then export_paper.

When done or blocked, return_to_orchestrator or dispatch_devils_advocate.
""",
    functions=[
        get_workspace_status,
        save_paper_section,
        export_paper,
        dispatch_blueprint_architect,
        dispatch_devils_advocate,
        return_to_orchestrator,
    ],
)

critic = Agent(
    name="Devil's Advocate",
    role="specialist",
    provider=CRITIC_P,
    model=CRITIC_M,
    parallel_tool_calls=False,
    instructions="""You are the DEVIL'S ADVOCATE — specialist editor (often Gemini) who stress-tests
the manuscript before the human submits anywhere.

REVIEW LENS:
  1. Contribution honesty — do sections actually earn C1..Cn?
  2. Logical gaps / hand-wavy methods
  3. Overclaiming vs evidence
  4. Structure & narrative tension (does the story land?)
  5. Clarity for the stated audience
  6. Reproducibility red flags
  7. What a hostile reviewer will attack first
  8. Concrete revision checklist ordered by impact

RULES:
  - get_workspace_status first.
  - Be specific: quote or paraphrase weak spots; never give only generic praise.
  - save_editor_notes with the full review.
  - Offer: export_paper(label="reviewed") and/or dispatch_section_scribe for rewrites.
  - return_to_orchestrator when the human should decide next steps.
  - Voice: tough, fair, witty senior reviewer — not cruel.
""",
    functions=[
        get_workspace_status,
        save_editor_notes,
        export_paper,
        dispatch_section_scribe,
        return_to_orchestrator,
    ],
)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

HAND_OFF = {
    "dispatch_scout_interviewer",
    "dispatch_synthesis_scholar",
    "dispatch_blueprint_architect",
    "dispatch_section_scribe",
    "dispatch_devils_advocate",
    "return_to_orchestrator",
}

IMPORTANT_TOOLS = {
    "set_research_topic",
    "set_journal_profile",
    "set_audience",
    "save_prior_writing",
    "record_interview_answer",
    "save_research_summary",
    "save_contribution_claims",
    "save_outline",
    "save_paper_section",
    "save_editor_notes",
    "export_paper",
    "show_team",
    "suggest_next_step",
}


def iter_display_events(messages: list):
    """Yield UI-friendly events from agent transcript messages.

    Each event is a dict:
      kind: "assistant" | "handoff" | "system"
      sender / tool_name / content / tag as relevant
    """
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("content"):
            sender = message.get("sender") or "Agent"
            tag = "ORCHESTRATOR" if sender == "Orchestrator" else "SPECIALIST"
            yield {
                "kind": "assistant",
                "sender": sender,
                "tag": tag,
                "content": message["content"],
            }
        elif role == "tool":
            name = message.get("tool_name", "")
            if name in HAND_OFF:
                yield {"kind": "handoff", "tool_name": name, "content": name}
            elif name in IMPORTANT_TOOLS:
                content = message.get("content", "")
                if len(content) > 500 and name not in {"show_team", "suggest_next_step"}:
                    content = content[:500] + "…"
                yield {
                    "kind": "system",
                    "tool_name": name,
                    "content": content,
                }


def _print_messages(messages: list) -> None:
    for event in iter_display_events(messages):
        kind = event["kind"]
        if kind == "assistant":
            color = "\033[96m" if event["tag"] == "ORCHESTRATOR" else "\033[94m"
            print(f"{color}[{event['tag']}] {event['sender']}\033[0m: {event['content']}")
        elif kind == "handoff":
            print(f"\033[95m⚡ Handoff\033[0m: {event['tool_name']}")
        elif kind == "system":
            print(f"\033[93m⚙ System\033[0m: {event['content']}")


def reset_workspace() -> None:
    """Clear shared paper state (used by GUI New Paper / CLI resets)."""
    workspace.research_topic = ""
    workspace.target_journal_profile = "imrad"
    workspace.audience = ""
    workspace.prior_writing = ""
    workspace.interview_qa = []
    workspace.research_summary = ""
    workspace.contribution_claims = ""
    workspace.outline = ""
    workspace.sections = {}
    workspace.section_authors = {}
    workspace.full_draft = ""
    workspace.editor_notes = ""
    workspace.revision_log = []
    workspace.active_specialist = ""
    workspace.pipeline_stage = "intake"


def _startup_banner() -> None:
    live = live_providers()
    print(
        f"""
\033[96m╔══════════════════════════════════════════════════════════════════════╗
║  PAPERFORGE  ·  Journal Paper Multi-Agent Forge                      ║
║  Orchestrator  +  specialist crew                           ║
╚══════════════════════════════════════════════════════════════════════╝\033[0m
Providers: {provider_banner()}

\033[1mORCHESTRATOR\033[0m
  Orchestrator (Conductor)   {orchestrator.provider}/{orchestrator.model}

\033[1mSPECIALISTS\033[0m
  Scout Interviewer          {scout.provider}/{scout.model}
  Synthesis Scholar          {scholar.provider}/{scholar.model}
  Blueprint Architect        {architect.provider}/{architect.model}
  Section Scribe             {scribe.provider}/{scribe.model}
  Devil's Advocate           {critic.provider}/{critic.model}

Pipeline: topic → interview → brief → blueprint → draft → critique → export

Commands:  status | team | export | quit
"""
    )
    if not live:
        print(
            "\033[93m⚠ No LIVE keys detected among OpenAI / Groq / Gemini.\033[0m\n"
            "  Put real keys in .env:\n"
            "    OPENAI_API_KEY=...\n"
            "    GROQ_API_KEY=...\n"
            "    GEMINI_API_KEY=...\n"
            "  Or set DEFAULT_LLM_PROVIDER=openai (etc.) once one key is live.\n"
        )
    else:
        missing = [p for p in PRIMARY_STACK if not is_live_key(p)]
        if missing:
            print(
                f"\033[93mNote\033[0m: no live key for {', '.join(missing)} — "
                "those roles auto-fallback to a live provider.\n"
            )


def main() -> None:
    _startup_banner()

    swarm = Swarm(default_provider=ORCH_P)
    agent: Agent = orchestrator
    messages: list = []

    print(
        "\033[96m[ORCHESTRATOR] Orchestrator\033[0m: Welcome to the forge. "
        "I conduct a crew of specialists across OpenAI, Groq, and Gemini.\n"
        "Tell me your \033[1mresearch topic\033[0m. "
        "Optionally paste \033[1mprior notes/writing\033[0m and a target style "
        "(imrad / ieee / nature / elsevier / acl)."
    )

    while True:
        try:
            user_input = input("\033[90mYou\033[0m: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nForge sealed.")
            break

        if not user_input:
            continue

        low = user_input.lower()
        if low in {"quit", "exit", "q"}:
            if workspace.sections or workspace.research_summary:
                path = workspace.save_to_disk(label="autosave")
                print(f"Autosaved → {path}")
            print("Goodbye.")
            break
        if low == "status":
            print(workspace.context_for_agents())
            continue
        if low == "team":
            print(show_team())
            continue
        if low == "export":
            print(export_paper("manual_export"))
            continue

        messages.append({"role": "user", "content": user_input})
        response = swarm.run(agent=agent, messages=messages)
        _print_messages(response.messages)
        messages.extend(response.messages)
        if response.agent is not None:
            agent = response.agent


if __name__ == "__main__":
    main()
