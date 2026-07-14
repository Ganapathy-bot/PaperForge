"""Build Blogger Atom import XML for the PaperForge post."""
from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
html_path = HERE / "paperforge_blog_post.html"
out_path = HERE / "paperforge_blogger_import.xml"

html_body = html_path.read_text(encoding="utf-8")
if "-->" in html_body[:800]:
    html_body = html_body.split("-->", 1)[1].lstrip()

title = (
    "PaperForge: Multi-Agent Journal Paper Writing with an "
    "Orchestrator and Specialist Crew"
)
safe = html_body.replace("]]>", "]]]]><![CDATA[>")
now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
blog_id = "3104599005283894449"

labels = ["AI", "Multi-Agent Systems", "Python", "Streamlit", "LLM", "Academic Writing"]
label_xml = "\n".join(
    f'    <category scheme="http://www.blogger.com/atom/ns#" term="{html.escape(t)}"/>'
    for t in labels
)

atom = f"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:openSearch="http://a9.com/-/spec/opensearchrss/1.0/"
      xmlns:blogger="http://schemas.google.com/blogger/2008"
      xmlns:gd="http://schemas.google.com/g/2005">
  <id>tag:blogger.com,1999:blog-{blog_id}.archive</id>
  <title type="html">AI and Full-Stack Projects</title>
  <generator>Blogger</generator>
  <entry>
    <category scheme="http://schemas.google.com/g/2005#kind"
              term="http://schemas.google.com/blogger/2008/kind#post"/>
{label_xml}
    <id>post-paperforge-2026-07-14</id>
    <author><name>Ganapathy</name></author>
    <title type="html">{html.escape(title)}</title>
    <published>{now}</published>
    <updated>{now}</updated>
    <content type="html"><![CDATA[{safe}]]></content>
  </entry>
</feed>
"""

out_path.write_text(atom, encoding="utf-8")
print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
