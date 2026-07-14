"""Copy PaperForge HTML to clipboard and open Blogger new-post editor."""
from __future__ import annotations

import subprocess
import sys
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = (HERE / "paperforge_blog_post.html").read_text(encoding="utf-8")
if "-->" in HTML[:800]:
    HTML = HTML.split("-->", 1)[1].lstrip()

TITLE = (
    "PaperForge: Multi-Agent Journal Paper Writing with an "
    "Orchestrator and Specialist Crew"
)

BLOGGER_NEW = "https://www.blogger.com/blog/post/edit/3104599005283894449/new"

# Clipboard (Windows)
try:
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value @'\n" + HTML.replace("'", "''") + "\n'@"],
        check=False,
    )
    # Fallback for large HTML via file
    clip_file = HERE / "_clipboard_payload.html"
    clip_file.write_text(HTML, encoding="utf-8")
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"Get-Content -Raw -Encoding UTF8 '{clip_file}' | Set-Clipboard",
        ],
        check=True,
    )
    print("HTML copied to clipboard.")
except Exception as e:
    print(f"Could not copy to clipboard automatically: {e}")
    print(f"Open manually: {HERE / 'paperforge_blog_post.html'}")

print(f"Title to paste:\n  {TITLE}")
print("Opening Blogger new post editor…")
print("1) Paste title")
print("2) Switch to HTML view")
print("3) Ctrl+V to paste body")
print("4) Add labels: AI, Multi-Agent Systems, Python, Streamlit, LLM, Academic Writing")
print("5) Publish")
webbrowser.open(BLOGGER_NEW)
