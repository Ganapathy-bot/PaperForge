# PaperForge: Multi-Agent Journal Paper Writing with an Orchestrator and Specialist Crew

Writing a journal paper is rarely a one-shot task. You clarify the topic, interview the domain, shape a research brief, lock contribution claims, draft section by section, then invite a harsh review before export.

That workflow is exactly what **PaperForge** automates — a multi-agent system with a Streamlit GUI that turns a research idea into a structured manuscript using an **orchestrator + specialist crew** across multiple LLMs.

![PaperForge Streamlit GUI](https://raw.githubusercontent.com/Ganapathy-bot/paperforge-assets/main/PaperForgeimage.png)

*PaperForge GUI at a glance: chat with the forge, pipeline progress on the left, manuscript and workspace tabs up top.*

## What is PaperForge?

PaperForge sits on a lightweight “agent from scratch” runtime (inspired by OpenAI Swarm ideas). There is no heavy framework graph. An agent is simply:

- **Instructions** — the role and goal  
- **An LLM** — provider + model (OpenAI, Groq, Gemini, OpenRouter, …)  
- **Tools** — Python functions the model can call  

A shared `PaperWorkspace` is the living memory of the paper: topic, journal profile, interview Q&A, research brief, contribution claims, outline, drafted sections, and editor notes.

> **Design choice:** we use *orchestrator* and *specialist* naming (not master/slave). The conductor routes work; specialists do interviews, briefs, outlines, drafting, and critique.

## The specialist crew

| Role | Job | Typical LLM fit |
|------|-----|-----------------|
| **Orchestrator** | Conducts the pipeline, captures topic/prior writing, dispatches specialists | OpenRouter / OpenAI-class models |
| **Scout Interviewer** | Sharp clarifying Q&A (gap, method, claims, limits) | Groq — speed |
| **Synthesis Scholar** | Research brief / abstract foundation | Broad synthesis models |
| **Blueprint Architect** | Contribution claims (C1…Cn) + section outline | Groq — structured brainstorming |
| **Section Scribe** | Full academic prose, section by section | Strong prose models |
| **Devil’s Advocate** | Adversarial editorial review + revision checklist | Critique-oriented models |

If one API key is missing or rate-limited, roles can fall back to another live provider so the forge keeps moving.

## The paper pipeline

```text
topic (+ prior writing)
   → Scout interview
   → Research brief
   → Contribution claims + outline
   → Section-by-section draft
   → Devil’s Advocate review
   → Export markdown → paper_output/
```

Journal profiles include `imrad`, `ieee`, `nature`, `elsevier`, and `acl`.

## The GUI (Streamlit)

- **Chat** — talk to the orchestrator and specialists; handoffs and tool results show inline  
- **Sidebar pipeline chips** — Topic → Interview → Brief → Outline → Draft → Review  
- **Quick setup** — research topic, journal profile, audience, prior writing  
- **Manuscript tab** — assembled draft, editor notes, download as Markdown  
- **Workspace tab** — Q&A, outline, sections, revision log  
- **Provider status** — live keys for OpenRouter, Groq, OpenAI, Gemini  

Chat shortcuts: `status`, `team`, `export`.

In the screenshot, the topic is **Insect Proteins**, the journal profile is **IEEE**, Topic and Interview are complete, and the active specialist is the **Synthesis Scholar**.

## How the agent loop works

1. Send conversation + system instructions to the active agent’s LLM  
2. If the model calls tools, execute the Python functions  
3. Feed results back into the conversation  
4. If a handoff tool returns another agent, switch the active agent  
5. Repeat until the turn finishes with a normal reply  

## Tech stack

- **Python** — core agents and workspace  
- **OpenAI-compatible SDK** — OpenAI, Groq, Gemini, OpenRouter, optional Ollama  
- **Streamlit** — browser GUI  
- **python-dotenv** — API keys from `.env`  
- **Markdown export** — drafts under `paper_output/`  

## Quick start

```bash
pip install -r requirements.txt
# add keys to .env
streamlit run gui_app.py
# or CLI
python journal_paper_multi_agent.py
```

Open `http://localhost:8501`, enter a research topic, and let the orchestrator dispatch the crew.

## Conclusion

**PaperForge** is a practical multi-agent writing studio: an orchestrator conducts the work, specialists handle interview, synthesis, blueprint, drafting, and critique, and a Streamlit GUI makes the pipeline visible end to end.

*Built with Python, multi-LLM providers, Streamlit, and a simple orchestrator + specialist agent loop.*

---

**Labels:** AI, Multi-Agent Systems, Python, Streamlit, LLM, Academic Writing  
**Hero image:** https://raw.githubusercontent.com/Ganapathy-bot/paperforge-assets/main/PaperForgeimage.png  
**Assets repo:** https://github.com/Ganapathy-bot/paperforge-assets  
