# PaperForge

**Multi-agent journal paper forge** — an orchestrator and specialist crew that turn a research idea into a structured manuscript, with a Streamlit GUI and multi-LLM support.

Built on a minimal agent runtime inspired by [OpenAI Swarm](https://github.com/openai/swarm) / [agent-from-scratch](https://github.com/hexo-ai/agent-from-scratch): readable Python, no heavy framework.

![PaperForge GUI](assets/PaperForgeimage.png)

*Streamlit UI: chat, pipeline progress, manuscript tabs, and quick setup.*

---

## Features

- **Orchestrator + specialists** (not master/slave)
  - Scout Interviewer — clarifying Q&A  
  - Synthesis Scholar — research brief  
  - Blueprint Architect — contribution claims + outline  
  - Section Scribe — section-by-section academic draft  
  - Devil’s Advocate — adversarial editorial review  
- **Pipeline:** topic → interview → brief → outline → draft → review → export  
- **Journal profiles:** `imrad` · `ieee` · `nature` · `elsevier` · `acl`  
- **Multi-LLM:** OpenAI, Groq, Gemini, OpenRouter (optional Ollama / DeepSeek)  
- **GUI:** `streamlit run gui_app.py`  
- **CLI:** `python journal_paper_multi_agent.py`  
- **Exports** Markdown drafts to `paper_output/`

---

## Quick start

### 1. Clone

```bash
git clone https://github.com/Ganapathy-bot/PaperForge.git
cd PaperForge
```

### 2. Environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.template .env   # Windows
# cp .env.template .env   # macOS/Linux
```

Edit `.env` and add at least one live API key:

```env
OPENAI_API_KEY=...
GROQ_API_KEY=...
GEMINI_API_KEY=...
OPENROUTER_API_KEY=...
```

Optional: force every agent onto one provider:

```env
DEFAULT_LLM_PROVIDER=openrouter
```

### 3. Run the GUI (recommended)

```bash
streamlit run gui_app.py
```

Open **http://localhost:8501**, set a research topic (chat or sidebar), and let the forge run.

### 4. Or run the CLI

```bash
python journal_paper_multi_agent.py
```

Commands in chat / CLI: `status` · `team` · `export` · `quit`

---

## Project layout

| Path | Role |
|------|------|
| `agent.py` | Core `Agent` + `Swarm` runtime (tool loop, handoffs, provider failover) |
| `llm_providers.py` | OpenAI-compatible multi-provider clients |
| `journal_paper_multi_agent.py` | PaperForge agents, workspace tools, CLI |
| `gui_app.py` | Streamlit front-end |
| `continue_paper.py` | Resume from an existing markdown draft |
| `single_agent_example.py` | Minimal weather-agent demo |
| `multi_agent_example.py` | Triage / sales / refunds handoff demo |
| `.env.template` | API key template (never commit real `.env`) |
| `paper_output/` | Generated manuscripts (gitignored) |

---

## How agents work

An agent is:

1. **Instructions** (goal / system prompt)  
2. An **LLM** (provider + model)  
3. **Tools** (Python functions)

`Swarm.run()` loops: LLM → optional tool calls → results → LLM → … → final reply.  
Handoffs are tools that return another `Agent` (e.g. `dispatch_section_scribe()`).

```text
User goal
   ↓
Orchestrator
   ↓ dispatch
Specialist (tools + shared PaperWorkspace)
   ↓ return_to_orchestrator
Next stage / export
```

---

## Educational demos

```bash
python single_agent_example.py   # weather + email tools
python multi_agent_example.py    # triage → sales / refunds
```

---

## Requirements

- Python 3.10+  
- Dependencies in `requirements.txt` (`openai`, `python-dotenv`, `streamlit`, `pydantic`)

---

## Blog & assets

- Project screenshot: [`assets/PaperForgeimage.png`](assets/PaperForgeimage.png)  
- Optional blog drafts under `blog/`  
- Hosted assets: [Ganapathy-bot/paperforge-assets](https://github.com/Ganapathy-bot/paperforge-assets)

---

## License & attribution

Educational multi-agent codebase. Core agent pattern is adapted from the open Swarm / agent-from-scratch lineage. PaperForge multi-agent paper workflow, multi-LLM layer, and Streamlit GUI are project-specific extensions.

---

## Contributing

PRs welcome for:

- Additional agent examples  
- Tracing / logging  
- GUI polish  
- Provider integrations  
