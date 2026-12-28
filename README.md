# Academic Research Blog (`research-blog`)

Zero-dependency academic static site built with Pure Python + KaTeX + lossless vector SVG figures, ready for **GitHub Pages** (`<username>.github.io`) and one-click PDF Writing Sample export (`Ctrl+P -> Save as PDF`).

## 1. Local Preview (Auto-Rebuilds on Save)

Double-click `preview.bat` or run:

```powershell
python build.py --serve --port 8090
```

Then open `http://127.0.0.1:8090`. Whenever you edit and save any Markdown file in `content/posts/*.md` or `content/pages/about.md`, the site rebuilds automatically in `< 50 ms`!

## 2. Writing Math & Callout Blocks

- **Inline math**: `$W_O^{(\ell, a)} \in \R^{d \times d_k}$` (preloaded macros: `\R`, `\Z`, `\E`, `\Prob`, `\norm{x}`, `\ip{x}{y}`, `\im`, `\ker`, `\rank`, `\tr`, `\spanv`, `\DKL`).
- **Display math** (underscores, `\begin{pmatrix}`, pipes `|` are 100% protected from Markdown corruption):
  ```latex
  $$
  M_{\mathrm{OV}}^{(1)} = \begin{pmatrix} 0 & 0 \\ I_2 & 0 \end{pmatrix}
  $$
  ```
- **Theorem / Proposition box**:
  ```markdown
  ::: theorem Proposition 1 (Title)
  Statement here...
  :::
  ```
- **Author Prose Placeholder** (`::: todo ... :::`): Highlighted in amber during drafting and automatically hidden if printed to PDF (`Ctrl+P`). Delete each `::: todo` block once you finish writing your own prose in that section.

## 3. Publishing Live to GitHub Pages (3 Commands)

Once you replace the `::: todo` shells with your own prose (and optionally pick your final GitHub username `<USER>`):

```powershell
git init -b main
git add .
git commit -m "Initial academic blog framework and vector figures"
gh repo create <USER>.github.io --public --source=. --remote=origin --push
```

Then in GitHub repo `Settings -> Pages -> Source`, select **GitHub Actions** — `.github/workflows/deploy.yml` will automatically publish your site at `https://<USER>.github.io` in ~15 seconds!
