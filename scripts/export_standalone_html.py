"""Export self-contained single-file HTML bundles (CSS + lossless SVG figures 100% inlined)
for easy private sharing via WeChat / Email / Slack without deploying to a public server.

Outputs to `exports/`:
  - `Jiaheng_Research_Notebook_Complete.html`: All 4 notes in ONE single self-contained HTML file with tab switcher!
  - `00-llm-mathematical-architecture.html` .. `03-induction-circuits-two-baton-relay.html`: Individual self-contained HTML files.
"""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

from sys import path as sys_path

BLOG_ROOT = Path(__file__).resolve().parents[1]
if str(BLOG_ROOT) not in sys_path:
    sys_path.insert(0, str(BLOG_ROOT))

import build  # noqa: E402


EXPORT_DIR = BLOG_ROOT / "exports"


def inline_svg_images(html_str: str, _base_dir: Path) -> str:
    """Replace every relative <img src="...svg"> with an inline base64 data:image/svg+xml URI."""

    def _repl(m: re.Match[str]) -> str:
        rel_src = html.unescape(m.group(1))
        clean_rel = re.sub(r"^(\.\./|\./)+", "", rel_src)
        svg_path = (BLOG_ROOT / clean_rel).resolve()
        if svg_path.exists() and svg_path.suffix.lower() == ".svg":
            b64 = base64.b64encode(svg_path.read_bytes()).decode("ascii")
            return f'<img src="data:image/svg+xml;base64,{b64}"'
        return m.group(0)

    return re.sub(r'<img src="([^"]+)"', _repl, html_str)


def make_individual_standalone(doc: build.DocItem, css_text: str) -> str:
    tags_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in doc.tags)
    toc_aside = (
        f'<aside class="post-toc"><div class="toc-heading">Contents</div>{doc.toc_html}</aside>'
        if doc.toc_html
        else ""
    )
    body_inlined = inline_svg_images(doc.body_html, BLOG_ROOT / "content" / "posts")
    # Neutralize relative cross-post links if opened as a single isolated file
    body_inlined = re.sub(
        r'href="\./([0-9a-zA-Z_-]+)\.html"',
        r'href="#top" title="See companion note: \1"',
        body_inlined,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(doc.title)} — {html.escape(build.SITE_CONFIG["site_title"])}</title>
  <style>
{css_text}
  </style>
  {build.KATEX_HEAD}
  <script>
    (function() {{
      const saved = localStorage.getItem('theme');
      if (saved === 'dark' || (!saved && window.matchMedia('(prefers-color-scheme: dark)').matches)) {{
        document.documentElement.classList.add('dark');
      }}
    }})();
    function toggleTheme() {{
      const isDark = document.documentElement.classList.toggle('dark');
      localStorage.setItem('theme', isDark ? 'dark' : 'light');
    }}
  </script>
</head>
<body id="top">
  <header class="site-header">
    <div class="container header-inner">
      <span class="brand">{html.escape(build.SITE_CONFIG["site_title"])}</span>
      <nav class="site-nav">
        <button class="theme-btn" onclick="window.print()" title="Export clean PDF">⎙ Save PDF</button>
        <button class="theme-btn" onclick="toggleTheme()" title="Toggle Light/Dark Mode">◐ Theme</button>
      </nav>
    </div>
  </header>

  <main class="container main-content">
    <div class="post-layout">
      <article class="post-article">
        <header class="post-header">
          <div class="post-meta">
            <span class="post-date">{html.escape(doc.date)}</span>
            <span class="status-pill status-live">{html.escape(doc.status)}</span>
            {tags_html}
          </div>
          <h1 class="post-title">{html.escape(doc.title)}</h1>
          {f'<p class="post-subtitle">{html.escape(doc.subtitle)}</p>' if doc.subtitle else ''}
        </header>
        <div class="post-body">
          {body_inlined}
        </div>
      </article>
      {toc_aside}
    </div>
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <span>&copy; 2026–2027 {html.escape(build.SITE_CONFIG["author"])} · Pure Mathematics &amp; Mechanistic Interpretability</span>
      <span>Standalone Self-Contained Note · Press <code>Ctrl+P</code> for clean PDF export</span>
    </div>
  </footer>
</body>
</html>
"""


def make_all_in_one_bundle(posts: list[build.DocItem], css_text: str) -> str:
    """Pack all 4 notes + interactive tab switcher into ONE single shareable HTML file."""
    tab_buttons = []
    tab_panels = []
    short_labels = [
        "00 · LLM Math Architecture",
        "01 · Refusal & 60° Split",
        "02 · Bilinear SFT vs DPO",
        "03 · Induction Circuits",
    ]

    for idx, doc in enumerate(posts):
        lbl = short_labels[idx] if idx < len(short_labels) else f"0{idx} · {doc.slug[:18]}"
        active_cls = " active-tab" if idx == 0 else ""
        disp_style = "block" if idx == 0 else "none"
        tab_buttons.append(
            f'<button class="note-tab-btn{active_cls}" id="btn-{html.escape(doc.slug)}" '
            f'onclick="switchNote(\'{html.escape(doc.slug)}\')">{html.escape(lbl)}</button>'
        )

        # Prefix heading IDs per slug so anchors never collide across tabs
        body_inlined = inline_svg_images(doc.body_html, BLOG_ROOT / "content" / "posts")
        body_prefixed = re.sub(
            r'(<h[1-4]\s+id=")([^"]+)(")',
            lambda m, s=doc.slug: f'{m.group(1)}{s}--{m.group(2)}{m.group(3)}',
            body_inlined,
        )
        # Turn cross-post ./00-...html links into instant in-page tab switches!
        body_prefixed = re.sub(
            r'href="\./([0-9a-zA-Z_-]+)\.html"',
            r'href="javascript:void(0)" onclick="switchNote(\'\1\')"',
            body_prefixed,
        )
        toc_prefixed = re.sub(
            r'href="#([^"]+)"',
            lambda m, s=doc.slug: f'href="#{s}--{m.group(1)}"',
            doc.toc_html,
        )
        tags_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in doc.tags)
        toc_aside = (
            f'<aside class="post-toc"><div class="toc-heading">Contents</div>{toc_prefixed}</aside>'
            if toc_prefixed
            else ""
        )

        tab_panels.append(
            f"""
            <section class="note-panel" id="panel-{html.escape(doc.slug)}" style="display:{disp_style}">
              <div class="post-layout">
                <article class="post-article">
                  <header class="post-header">
                    <div class="post-meta">
                      <span class="post-date">{html.escape(doc.date)}</span>
                      <span class="status-pill status-live">{html.escape(doc.status)}</span>
                      {tags_html}
                    </div>
                    <h1 class="post-title">{html.escape(doc.title)}</h1>
                    {f'<p class="post-subtitle">{html.escape(doc.subtitle)}</p>' if doc.subtitle else ''}
                  </header>
                  <div class="post-body">
                    {body_prefixed}
                  </div>
                </article>
                {toc_aside}
              </div>
            </section>
            """
        )

    extra_css = """
    .tab-bar-wrap {
      background: var(--surface-alt);
      border-bottom: 1px solid var(--border);
      padding: 10px 0;
    }
    .tab-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .note-tab-btn {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif;
      font-size: 13.5px;
      font-weight: 600;
      padding: 7px 14px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--muted);
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .note-tab-btn:hover {
      border-color: var(--accent);
      color: var(--text);
    }
    .note-tab-btn.active-tab {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }
    @media print {
      .tab-bar-wrap { display: none !important; }
    }
    """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(build.SITE_CONFIG["site_title"])} — Complete 4-Note Bundle</title>
  <style>
{css_text}
{extra_css}
  </style>
  {build.KATEX_HEAD}
  <script>
    (function() {{
      const saved = localStorage.getItem('theme');
      if (saved === 'dark' || (!saved && window.matchMedia('(prefers-color-scheme: dark)').matches)) {{
        document.documentElement.classList.add('dark');
      }}
    }})();
    function toggleTheme() {{
      const isDark = document.documentElement.classList.toggle('dark');
      localStorage.setItem('theme', isDark ? 'dark' : 'light');
    }}
    function switchNote(slug) {{
      document.querySelectorAll('.note-panel').forEach(el => {{ el.style.display = 'none'; }});
      document.querySelectorAll('.note-tab-btn').forEach(btn => {{ btn.classList.remove('active-tab'); }});
      const panel = document.getElementById('panel-' + slug);
      const btn = document.getElementById('btn-' + slug);
      if (panel) panel.style.display = 'block';
      if (btn) btn.classList.add('active-tab');
      window.scrollTo({{ top: 0, behavior: 'smooth' }});
    }}
  </script>
</head>
<body>
  <header class="site-header">
    <div class="container header-inner">
      <span class="brand">{html.escape(build.SITE_CONFIG["site_title"])}</span>
      <nav class="site-nav">
        <button class="theme-btn" onclick="window.print()" title="Print current note to PDF">⎙ Save PDF</button>
        <button class="theme-btn" onclick="toggleTheme()" title="Toggle Light/Dark Mode">◐ Theme</button>
      </nav>
    </div>
  </header>

  <div class="tab-bar-wrap">
    <div class="container tab-bar">
      {"".join(tab_buttons)}
    </div>
  </div>

  <main class="container main-content">
    {"".join(tab_panels)}
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <span>&copy; 2026–2027 {html.escape(build.SITE_CONFIG["author"])} · Pure Mathematics &amp; Mechanistic Interpretability</span>
      <span>Self-Contained All-in-One Bundle · Click any top tab to switch notes, or press <code>Ctrl+P</code> to export PDF</span>
    </div>
  </footer>
</body>
</html>
"""


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    conv = build.MathSafeMarkdownConverter()
    css_text = (BLOG_ROOT / "assets" / "style.css").read_text(encoding="utf-8")

    posts: list[build.DocItem] = []
    for p in sorted((BLOG_ROOT / "content" / "posts").glob("*.md")):
        doc = build.load_doc(p, conv)
        if not doc.hidden:
            posts.append(doc)
        else:
            stale = EXPORT_DIR / f"{doc.slug}.html"
            if stale.exists():
                stale.unlink()
    posts.sort(key=lambda d: (d.order, d.date))

    for doc in posts:
        out_file = EXPORT_DIR / f"{doc.slug}.html"
        out_file.write_text(make_individual_standalone(doc, css_text), encoding="utf-8")
        print(f"[export] {out_file.name} ({out_file.stat().st_size / 1024:.1f} KB)")

    bundle_file = EXPORT_DIR / "Jiaheng_Research_Notebook_Complete.html"
    bundle_file.write_text(make_all_in_one_bundle(posts, css_text), encoding="utf-8")
    print(f"[export] ALL-IN-ONE: {bundle_file.name} ({bundle_file.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
