"""
Continue PaperForge from an existing markdown draft:
  remaining sections → Devil's Advocate review → export.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from dotenv import load_dotenv

_ = load_dotenv(override=True)

from agent import Swarm
from journal_paper_multi_agent import (
    workspace,
    orchestrator,
    scribe,
    critic,
    _print_messages,
)


def _parse_draft(path: Path) -> None:
    text = path.read_text(encoding="utf-8")

    # Title
    m = re.search(r"^#\s+(.+)$", text, re.M)
    if m:
        workspace.research_topic = m.group(1).strip().rstrip(".")
    workspace.target_journal_profile = "ieee"

    # Contribution claims
    m = re.search(
        r"## Contribution Claims\s*\n(.+?)(?=\n## |\Z)",
        text,
        re.S,
    )
    if m:
        workspace.contribution_claims = m.group(1).strip()

    # Outline
    m = re.search(
        r"## Structural Blueprint\s*\n(.+?)(?=\n## |\Z)",
        text,
        re.S,
    )
    if m:
        workspace.outline = m.group(1).strip()

    # Sections: ## Name <!-- drafted by ... --> or plain ## Name
    for m in re.finditer(
        r"^## (.+?)(?:\s*<!-- drafted by (.+?) -->)?\s*\n([\s\S]*?)(?=^## |\Z)",
        text,
        re.M,
    ):
        title = m.group(1).strip()
        if title in {
            "Contribution Claims",
            "Structural Blueprint",
            "Abstract / Research Brief",
            "Editorial Review",
            "Multi-agent provenance",
        } or title.startswith("Multi-agent"):
            continue
        # skip provenance footer sections
        if "provenance" in title.lower() or title.startswith("---"):
            continue
        author = (m.group(2) or "").strip()
        body = m.group(3).strip()
        # strip trailing provenance block
        body = re.split(r"\n---\s*\n", body)[0].strip()
        if not body or title in {"Contribution Claims", "Structural Blueprint"}:
            continue
        workspace.sections[title] = body
        if author:
            workspace.section_authors[title] = author

    # Prior writing = full existing draft for continuity
    workspace.prior_writing = text[:12000]
    workspace.pipeline_stage = "drafting"
    workspace.research_summary = workspace.sections.get("Abstract", "")
    workspace.assemble_full_draft()


def _chat(swarm: Swarm, agent, messages: list, user_text: str):
    messages.append({"role": "user", "content": user_text})
    response = swarm.run(agent=agent, messages=messages)
    _print_messages(response.messages)
    messages.extend(response.messages)
    return response.agent or agent, messages


def main() -> None:
    draft = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "paper_output/Federated_learning_for_multi-hospital_ch_draft_20260709_231926.md"
    )
    if not draft.exists():
        # fall back to newest draft
        candidates = sorted(
            Path("paper_output").glob("*_draft_*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            print(f"No draft found at {draft}")
            sys.exit(1)
        draft = candidates[0]

    print(f"Loading draft: {draft}")
    _parse_draft(draft)
    print(workspace.dashboard())
    print(f"Already drafted: {list(workspace.sections.keys())}")

    swarm = Swarm(default_provider=orchestrator.provider)
    messages: list = []
    agent = scribe

    remaining = [
        "Related Work",
        "Method",
        "Experiments",
        "Conclusion",
    ]
    # skip if already present
    remaining = [s for s in remaining if s not in workspace.sections]

    if remaining:
        prompt = f"""You are continuing an in-progress IEEE journal draft.

Topic: {workspace.research_topic}
Already written sections: {list(workspace.sections.keys())}
Still needed (write ALL of these now, one save_paper_section each): {remaining}

Rules:
- Call get_workspace_status first.
- Use the outline, contribution claims, and prior draft already in the workspace.
- Do NOT rewrite Abstract or Introduction unless fixing a tiny continuity issue.
- Academic tone; [CITATION NEEDED: hint]; [RESULT PLACEHOLDER: ...] for fake numbers.
- After each section: save_paper_section(section_title, content, drafted_by="openrouter/openai/gpt-4o-mini")
- When all remaining sections are saved, call export_paper(label="full_draft")
- Then dispatch_devils_advocate OR return_to_orchestrator after export.
"""
        agent, messages = _chat(swarm, agent, messages, prompt)
    else:
        print("All core sections already present.")

    # Ensure export after sections
    if workspace.sections and not any(
        "export" in (m.get("content") or "").lower()
        for m in messages
        if m.get("role") == "tool"
    ):
        path = workspace.save_to_disk(label="full_draft")
        print(f"Exported: {path}")

    # Editorial review
    agent = critic
    review_prompt = """Perform a full Devil's Advocate editorial review of the complete manuscript
in the workspace (all sections, claims, outline).

1) get_workspace_status
2) Write a structured review: strengths, gaps, hostile-reviewer attacks, prioritized revisions
3) save_editor_notes with the full review
4) export_paper(label="reviewed")
5) Summarize the top 5 revision actions for the human author.
"""
    agent, messages = _chat(swarm, agent, messages, review_prompt)

    # Final export if critic didn't
    path = workspace.save_to_disk(label="reviewed_final")
    print("\n" + workspace.dashboard())
    print(f"\nFinal export: {path}")
    print(f"Sections: {list(workspace.sections.keys())}")
    if workspace.editor_notes:
        print(f"Editor notes: {len(workspace.editor_notes)} chars")


if __name__ == "__main__":
    main()
