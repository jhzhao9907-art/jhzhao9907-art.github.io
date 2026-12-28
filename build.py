"""Zero-dependency Academic Math & Mechanistic Interpretability Static Blog Builder.

Features:
- Pure Python 3.10+ standard library (zero npm/Hugo/Jekyll bloat; builds in <0.1s).
- Shields fenced code blocks and inline code FIRST, then shields LaTeX math ($$...$$, \\[...\\], $...$, \\(...\\))
  BEFORE Markdown parsing so underscores, matrices (\\begin{pmatrix}), pipes, and asterisks never break.
- Supports custom academic blocks:
    ::: theorem Proposition 1 (Swap Invariance)
    ...
    :::
    ::: todo
    [Write your English prose here...]
    :::
- Supports GFM tables, automatic Table of Contents, KaTeX macros, Light/Dark mode, and @media print PDF export.
- Built-in live auto-rebuild dev server: `python build.py --serve --port 8090`
"""

from __future__ import annotations

import argparse
import functools
import html
import http.server
import os
import re
import shutil
import socketserver
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONTENT_POSTS = ROOT / "content" / "posts"
CONTENT_PAGES = ROOT / "content" / "pages"
ASSETS_DIR = ROOT / "assets"
SITE_DIR = ROOT / "_site"


SITE_CONFIG = {
    "site_title": "Jiaheng's Research Notebook",
    "tagline": "Pure Mathematics (Algebra & Topology) → Study & White-Box Lab Notes on LLM Architecture (Qwen2.5-1.5B)",
    "author": "Jiaheng",
    "github_url": "https://github.com/jhzhao9907-art",
}


@dataclass
class DocItem:
    slug: str
    title: str
    subtitle: str = ""
    date: str = ""
    tags: list[str] = field(default_factory=list)
    summary: str = ""
    status: str = "Draft Shell"
    order: int = 100
    hidden: bool = False
    body_html: str = ""
    toc_html: str = ""
    source_path: Path | None = None


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML-style frontmatter delimited by --- lines."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("\n---", 1)
    if len(parts) < 2:
        return {}, raw
    fm_block = parts[0][3:].strip()
    body = parts[1].lstrip("\r\n")
    meta: dict[str, str] = {}
    for line in fm_block.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip().strip('"').strip("'")
        meta[k.strip()] = v
    return meta, body


def slugify(text: str) -> str:
    clean = re.sub(r"<[^>]+>", "", text)
    clean = re.sub(r"[^\w\s-]", "", clean).strip().lower()
    return re.sub(r"[\s_]+", "-", clean) or "section"


class MathSafeMarkdownConverter:
    """Markdown -> HTML converter that shields code & LaTeX equations completely before formatting."""

    def convert(self, md: str) -> tuple[str, str]:
        placeholders: dict[str, str] = {}
        counter = 0

        def stash(rendered_html: str) -> str:
            nonlocal counter
            key = f"@@STASH_{counter:05d}@@"
            counter += 1
            placeholders[key] = rendered_html
            return key

        text = md.replace("\r\n", "\n")

        # 1. Shield fenced code blocks ```lang ... ```
        def _repl_fenced(m: re.Match[str]) -> str:
            lang = m.group(1).strip()
            code = html.escape(m.group(2))
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            return stash(f"<pre><code{cls}>{code}</code></pre>")

        text = re.sub(r"```([^\n`]*)\n(.*?)```", _repl_fenced, text, flags=re.DOTALL)

        # 2. Shield inline code `...`
        def _repl_inline_code(m: re.Match[str]) -> str:
            return stash(f"<code>{html.escape(m.group(1))}</code>")

        text = re.sub(r"`([^`\n]+)`", _repl_inline_code, text)

        # 2b. Strip HTML comments <!-- ... --> (after code blocks are shielded)
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)

        # 3. Shield display math $$...$$ and \[...\]
        def _repl_display_dollar(m: re.Match[str]) -> str:
            inner = html.escape(m.group(1).strip())
            return stash(f'<div class="math-display">$${inner}$$</div>')

        text = re.sub(r"\$\$(.*?)\$\$", _repl_display_dollar, text, flags=re.DOTALL)
        text = re.sub(
            r"\\\[(.*?)\\\]",
            lambda m: stash(f'<div class="math-display">$${html.escape(m.group(1).strip())}$$</div>'),
            text,
            flags=re.DOTALL,
        )

        # 4. Shield escaped literal dollar \$
        text = text.replace(r"\$", stash("&#36;"))

        # 5. Shield inline math \(...\) and $...$
        text = re.sub(
            r"\\\((.*?)\\\)",
            lambda m: stash(f'<span class="math-inline">${html.escape(m.group(1))}$</span>'),
            text,
            flags=re.DOTALL,
        )

        def _repl_inline_dollar(m: re.Match[str]) -> str:
            inner = html.escape(m.group(1))
            return stash(f'<span class="math-inline">${inner}$</span>')

        text = re.sub(r"(?<!\$)\$(?!\s)([^\$\n]+?)(?<!\s)\$(?!\$)", _repl_inline_dollar, text)

        # 6. Custom fenced academic callout blocks: ::: kind Optional Title \n ... \n :::
        def _repl_custom_block(m: re.Match[str]) -> str:
            kind = m.group(1).strip().lower()
            title = m.group(2).strip()
            inner_md = m.group(3).strip()
            inner_html, _ = self._parse_blocks(inner_md, collect_toc=False)
            default_titles = {
                "theorem": "Proposition / Theorem",
                "proof": "Proof",
                "definition": "Definition",
                "summary": "Summary",
                "todo": "Author Prose Slot (Write in Your Own Words)",
                "note": "Note",
                "comment": "Comment",
                "finding": "Empirical Finding",
            }
            head = title if title else default_titles.get(kind, kind.capitalize())
            return stash(
                f'<div class="callout callout-{html.escape(kind)}">'
                f'<div class="callout-title">{self._inline(head)}</div>'
                f'<div class="callout-body">{inner_html}</div>'
                f"</div>"
            )

        text = re.sub(
            r"^::: +([a-zA-Z0-9_-]+) *([^\n]*)\n(.*?)^:::\s*$",
            _repl_custom_block,
            text,
            flags=re.MULTILINE | re.DOTALL,
        )

        # 7. Parse standard Markdown blocks
        body_html, toc_items = self._parse_blocks(text, collect_toc=True)

        # 8. Unstash recursively (custom blocks may contain stashed math/code)
        for _ in range(4):
            changed = False
            for k, v in placeholders.items():
                if k in body_html:
                    body_html = body_html.replace(k, v)
                    changed = True
            if not changed:
                break

        toc_html = ""
        if toc_items:
            lis = []
            for level, anchor, label in toc_items:
                clean_lbl = label
                for k, v in placeholders.items():
                    if k in clean_lbl:
                        clean_lbl = clean_lbl.replace(k, v)
                indent_cls = "toc-h3" if level >= 3 else "toc-h2"
                lis.append(f'<li class="{indent_cls}"><a href="#{anchor}">{clean_lbl}</a></li>')
            toc_html = '<ul class="toc-list">' + "".join(lis) + "</ul>"

        return body_html, toc_html

    def _inline(self, s: str) -> str:
        # Images ![alt](src) or ![alt](src "caption")
        s = re.sub(
            r'!\[([^\]]*)\]\(([^\s")]+)(?:\s+"([^"]*)")?\)',
            lambda m: (
                f'<figure class="md-figure"><img src="{html.escape(m.group(2))}" '
                f'alt="{html.escape(m.group(1))}" loading="lazy" />'
                + (
                    f"<figcaption>{m.group(3) if m.group(3) is not None else m.group(1)}</figcaption>"
                    if (m.group(3) if m.group(3) is not None else m.group(1))
                    else ""
                )
                + "</figure>"
            ),
            s,
        )
        # Links [label](url)
        s = re.sub(
            r"\[([^\]]+)\]\(([^)]+)\)",
            lambda m: f'<a href="{html.escape(m.group(2))}">{m.group(1)}</a>',
            s,
        )
        # Bold **...**
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        # Italic *...*
        s = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", s)
        return s

    def _parse_blocks(self, text: str, collect_toc: bool) -> tuple[str, list[tuple[int, str, str]]]:
        lines = text.split("\n")
        out: list[str] = []
        toc: list[tuple[int, str, str]] = []
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            # Raw HTML / stashed block on its own line
            if stripped.startswith(("@@STASH_", "<div", "<figure", "<iframe", "<svg")):
                if re.match(r"^@@STASH_\d+@@$", stripped):
                    out.append(stripped)
                    i += 1
                    continue
                if stripped.startswith(("<div", "<figure", "<iframe", "<svg")):
                    block_lines = [line]
                    i += 1
                    while i < n and lines[i].strip():
                        block_lines.append(lines[i])
                        i += 1
                    out.append("\n".join(block_lines))
                    continue

            # Standalone Markdown image/figure line ![alt](src "caption")
            if stripped.startswith("![") and stripped.endswith(")"):
                out.append(self._inline(stripped))
                i += 1
                continue

            # Horizontal rule
            if re.match(r"^---+\s*$", stripped):
                out.append("<hr />")
                i += 1
                continue

            # Headings
            m_head = re.match(r"^(#{1,4})\s+(.+)$", stripped)
            if m_head:
                lvl = len(m_head.group(1))
                raw_title = m_head.group(2).strip()
                rendered_title = self._inline(raw_title)
                anchor = slugify(re.sub(r"@@STASH_\d+@@", "", raw_title))
                if collect_toc and lvl in (2, 3):
                    toc.append((lvl, anchor, rendered_title))
                out.append(f'<h{lvl} id="{anchor}">{rendered_title}</h{lvl}>')
                i += 1
                continue

            # GFM Table
            if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:-]+\|[\s|:-]*$", lines[i + 1].strip()):
                tbl_lines = [stripped]
                i += 1
                while i < n and "|" in lines[i].strip() and lines[i].strip():
                    tbl_lines.append(lines[i].strip())
                    i += 1
                out.append(self._render_table(tbl_lines))
                continue

            # Blockquote
            if stripped.startswith(">"):
                q_lines = []
                while i < n and lines[i].strip().startswith(">"):
                    q_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                    i += 1
                q_html, _ = self._parse_blocks("\n".join(q_lines), collect_toc=False)
                out.append(f"<blockquote>{q_html}</blockquote>")
                continue

            # Unordered or Ordered List
            m_ul = re.match(r"^[-*]\s+(.+)$", stripped)
            m_ol = re.match(r"^\d+\.\s+(.+)$", stripped)
            if m_ul or m_ol:
                tag = "ul" if m_ul else "ol"
                pattern = r"^[-*]\s+(.+)$" if m_ul else r"^\d+\.\s+(.+)$"
                items: list[str] = []
                while i < n:
                    s_cur = lines[i].strip()
                    m_item = re.match(pattern, s_cur)
                    if not m_item:
                        break
                    item_chunks = [m_item.group(1)]
                    i += 1
                    while i < n and lines[i].startswith(("  ", "\t")) and lines[i].strip():
                        item_chunks.append(lines[i].strip())
                        i += 1
                    items.append(f"<li>{self._inline(' '.join(item_chunks))}</li>")
                out.append(f"<{tag}>{''.join(items)}</{tag}>")
                continue

            # Standalone image line
            if re.match(r"^!\[[^\]]*\]\([^)]+\)\s*$", stripped):
                out.append(self._inline(stripped))
                i += 1
                continue

            # Paragraph
            p_lines = [stripped]
            i += 1
            while i < n:
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt.startswith(("#", ">", "- ", "* ", ":::"))
                    or re.match(r"^\d+\.\s+", nxt)
                    or re.match(r"^---+\s*$", nxt)
                    or re.match(r"^@@STASH_\d+@@$", nxt)
                ):
                    break
                p_lines.append(nxt)
                i += 1
            out.append(f"<p>{self._inline(' '.join(p_lines))}</p>")

        return "\n".join(out), toc

    def _render_table(self, tbl_lines: list[str]) -> str:
        def split_row(r: str) -> list[str]:
            r = r.strip()
            if r.startswith("|"):
                r = r[1:]
            if r.endswith("|"):
                r = r[:-1]
            return [c.strip() for c in r.split("|")]

        headers = split_row(tbl_lines[0])
        align_cells = split_row(tbl_lines[1])
        aligns: list[str] = []
        for ac in align_cells:
            if ac.startswith(":") and ac.endswith(":"):
                aligns.append("center")
            elif ac.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")

        ths = "".join(
            f'<th style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{self._inline(h)}</th>'
            for idx, h in enumerate(headers)
        )
        trs = []
        for row_str in tbl_lines[2:]:
            cols = split_row(row_str)
            tds = "".join(
                f'<td style="text-align:{aligns[idx] if idx < len(aligns) else "left"}">{self._inline(c)}</td>'
                for idx, c in enumerate(cols)
            )
            trs.append(f"<tr>{tds}</tr>")
        return f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


KATEX_HEAD = r"""
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
    onload="renderMathInElement(document.body, {
      delimiters: [
        {left: '$$', right: '$$', display: true},
        {left: '$', right: '$', display: false}
      ],
      macros: {
        '\\R': '\\mathbb{R}',
        '\\Z': '\\mathbb{Z}',
        '\\E': '\\mathbb{E}',
        '\\Prob': '\\mathbb{P}',
        '\\norm': '\\left\\|#1\\right\\|',
        '\\ip': '\\left\\langle #1, #2 \\right\\rangle',
        '\\im': '\\operatorname{im}',
        '\\ker': '\\operatorname{ker}',
        '\\rank': '\\operatorname{rank}',
        '\\tr': '\\operatorname{tr}',
        '\\spanv': '\\operatorname{span}',
        '\\DKL': 'D_{\\mathrm{KL}}'
      },
      throwOnError: false
    });"></script>
"""


def render_shell(title: str, active_nav: str, main_html: str, root_prefix: str = ".") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)} — {html.escape(SITE_CONFIG["site_title"])}</title>
  <link rel="stylesheet" href="{root_prefix}/assets/style.css" />
  {KATEX_HEAD}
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
<body>
  <header class="site-header">
    <div class="container header-inner">
      <a class="brand" href="{root_prefix}/index.html">{html.escape(SITE_CONFIG["site_title"])}</a>
      <nav class="site-nav">
        <a href="{root_prefix}/index.html" class="{'active' if active_nav == 'home' else ''}">Notes &amp; Posts</a>
        <a href="{root_prefix}/about.html" class="{'active' if active_nav == 'about' else ''}">Mathematics &amp; About</a>
        <a href="{html.escape(SITE_CONFIG["github_url"])}" target="_blank" rel="noopener">GitHub</a>
        <button class="theme-btn" onclick="toggleTheme()" title="Toggle Light/Dark Mode">◐ Theme</button>
      </nav>
    </div>
  </header>

  <main class="container main-content">
    {main_html}
  </main>

  <footer class="site-footer">
    <div class="container footer-inner">
      <span>&copy; 2026–2027 {html.escape(SITE_CONFIG["author"])} · Pure Mathematics &amp; Mechanistic Interpretability</span>
      <span>Built with MathSafe Python Static Engine + KaTeX · Press <code>Ctrl+P</code> on any note for clean PDF export</span>
    </div>
  </footer>
</body>
</html>
"""


def load_doc(md_path: Path, conv: MathSafeMarkdownConverter) -> DocItem:
    raw = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    body_html, toc_html = conv.convert(body)
    tags = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
    return DocItem(
        slug=md_path.stem,
        title=meta.get("title", md_path.stem),
        subtitle=meta.get("subtitle", ""),
        date=meta.get("date", ""),
        tags=tags,
        summary=meta.get("summary", ""),
        status=meta.get("status", "Published"),
        order=int(meta.get("order", "100")),
        hidden=meta.get("hidden", "").strip().lower() in ("true", "1", "yes"),
        body_html=body_html,
        toc_html=toc_html,
        source_path=md_path,
    )


def build_site() -> None:
    t0 = time.time()
    conv = MathSafeMarkdownConverter()

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    for child in list(SITE_DIR.iterdir()):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass
    (SITE_DIR / "posts").mkdir(parents=True, exist_ok=True)
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # Copy assets (CSS, SVG figures, interactive widgets)
    if ASSETS_DIR.exists():
        shutil.copytree(ASSETS_DIR, SITE_DIR / "assets", dirs_exist_ok=True)

    # Build posts (skipping hidden drafts)
    posts: list[DocItem] = []
    if CONTENT_POSTS.exists():
        for p in sorted(CONTENT_POSTS.glob("*.md")):
            doc = load_doc(p, conv)
            if not doc.hidden:
                posts.append(doc)
    posts.sort(key=lambda d: (d.order, d.date), reverse=False)

    for doc in posts:
        tags_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in doc.tags)
        status_cls = "status-shell" if "shell" in doc.status.lower() or "draft" in doc.status.lower() else "status-live"
        toc_aside = (
            f'<aside class="post-toc"><div class="toc-heading">Contents</div>{doc.toc_html}</aside>'
            if doc.toc_html
            else ""
        )
        post_main = f"""
        <div class="post-layout">
          <article class="post-article">
            <header class="post-header">
              <div class="post-meta">
                <span class="post-date">{html.escape(doc.date)}</span>
                <span class="status-pill {status_cls}">{html.escape(doc.status)}</span>
                {tags_html}
              </div>
              <h1 class="post-title">{html.escape(doc.title)}</h1>
              {f'<p class="post-subtitle">{html.escape(doc.subtitle)}</p>' if doc.subtitle else ''}
            </header>
            <div class="post-body">
              {doc.body_html}
            </div>
          </article>
          {toc_aside}
        </div>
        """
        out_path = SITE_DIR / "posts" / f"{doc.slug}.html"
        out_path.write_text(render_shell(doc.title, "home", post_main, root_prefix=".."), encoding="utf-8")

    # Build About page
    about_path = CONTENT_PAGES / "about.md"
    if about_path.exists():
        about_doc = load_doc(about_path, conv)
        about_html = f'<article class="page-article"><h1>{html.escape(about_doc.title)}</h1><div class="post-body">{about_doc.body_html}</div></article>'
        (SITE_DIR / "about.html").write_text(render_shell(about_doc.title, "about", about_html, root_prefix="."), encoding="utf-8")

    # Build Index page
    cards = []
    for doc in posts:
        tags_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in doc.tags)
        status_cls = "status-shell" if "shell" in doc.status.lower() or "draft" in doc.status.lower() else "status-live"
        cards.append(
            f"""
            <a class="post-card" href="./posts/{doc.slug}.html">
              <div class="post-meta">
                <span class="post-date">{html.escape(doc.date)}</span>
                <span class="status-pill {status_cls}">{html.escape(doc.status)}</span>
                {tags_html}
              </div>
              <h2 class="card-title">{html.escape(doc.title)}</h2>
              {f'<p class="card-summary">{html.escape(doc.summary)}</p>' if doc.summary else ''}
            </a>
            """
        )

    intro_html = ""
    intro_path = CONTENT_PAGES / "intro.md"
    if intro_path.exists():
        intro_doc = load_doc(intro_path, conv)
        intro_html = (
            f'<div class="hero-intro post-body">'
            f'<div class="hero-intro-label">{html.escape(intro_doc.title)}</div>'
            f"{intro_doc.body_html}"
            f"</div>"
        )

    index_main = f"""
    <section class="hero">
      <h1>{html.escape(SITE_CONFIG["site_title"])}</h1>
      <p class="hero-sub">{html.escape(SITE_CONFIG["tagline"])}</p>
      {intro_html}
    </section>
    <section class="post-list">
      {''.join(cards)}
    </section>
    """
    (SITE_DIR / "index.html").write_text(render_shell("Home", "home", index_main, root_prefix="."), encoding="utf-8")
    print(f"[build.py] Built {len(posts)} posts -> {SITE_DIR} in {(time.time() - t0)*1000:.1f} ms.")


def snapshot_mtimes() -> dict[str, float]:
    snap: dict[str, float] = {}
    for folder in (CONTENT_POSTS, CONTENT_PAGES, ASSETS_DIR):
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.is_file():
                snap[str(p)] = p.stat().st_mtime
    return snap


def watch_loop() -> None:
    last = snapshot_mtimes()
    while True:
        time.sleep(0.8)
        cur = snapshot_mtimes()
        if cur != last:
            try:
                build_site()
            except Exception as exc:
                print(f"[watch] Build error: {exc}")
            last = cur


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or preview the academic research blog.")
    parser.add_argument("--serve", action="store_true", help="Serve _site locally with auto-rebuild on file save.")
    parser.add_argument("--port", type=int, default=8090, help="Local preview port (default: 8090).")
    args = parser.parse_args()

    build_site()
    if args.serve:
        t = threading.Thread(target=watch_loop, daemon=True)
        t.start()
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE_DIR))
        with socketserver.TCPServer(("127.0.0.1", args.port), handler) as httpd:
            print(f"[preview] Live at http://127.0.0.1:{args.port} (watching content/ & assets/ for changes; Ctrl+C to stop)", flush=True)
            httpd.serve_forever()


if __name__ == "__main__":
    main()
