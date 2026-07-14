# Publish PaperForge post to ganapathyiot.blogspot.com

Blog: https://ganapathyiot.blogspot.com/  
Blog ID: `3104599005283894449`

## Ready assets

| File | Purpose |
|------|---------|
| `paperforge_blog_post.html` | Paste into Blogger **HTML** editor |
| `paperforge_blog_post.md` | Markdown source / preview |
| `paperforge_blogger_import.xml` | One-file Blogger **Import** |
| Hero image (hosted) | https://raw.githubusercontent.com/Ganapathy-bot/paperforge-assets/main/PaperForgeimage.png |

Public assets repo: https://github.com/Ganapathy-bot/paperforge-assets

**Suggested title**  
PaperForge: Multi-Agent Journal Paper Writing with an Orchestrator and Specialist Crew

**Labels**  
`AI`, `Multi-Agent Systems`, `Python`, `Streamlit`, `LLM`, `Academic Writing`

---

## Option A — Paste into new post (recommended, ~2 minutes)

1. Open: https://www.blogger.com/blog/post/edit/3104599005283894449/new  
2. Sign in as the owner of **ganapathyiot**.
3. Paste the title above.
4. Switch the editor to **HTML** view (not Compose).
5. Open `paperforge_blog_post.html`, copy everything, paste into the HTML editor.
6. Switch back to Compose once to confirm the screenshot loads.
7. Add labels listed above.
8. Click **Publish**.

Optional helper (copies HTML to clipboard and opens the editor):

```powershell
python blog/open_blogger_editor.py
```

---

## Option B — Blogger import XML

1. Open: https://www.blogger.com/ → your blog → **Settings** → **Manage blog** → **Import**.
2. Upload `blog/paperforge_blogger_import.xml`.
3. Confirm import / publish the imported post.
4. Fix permalink/slug if needed.

---

## Option C — Blogger API (for later automation)

Requires a Google Cloud OAuth Desktop client with **Blogger API** enabled, plus:

```bash
pip install google-api-python-client google-auth-oauthlib
# place client_secret.json in blog/
python blog/publish_blogger_api.py
```

(Not configured yet — no OAuth client in this environment.)
