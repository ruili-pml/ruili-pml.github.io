# ruili-pml.github.io

Push to GitHub and the site rebuilds itself. If a note has a problem, the build stops, the live site stays as it was, and the log names the file and macro.

**One-time setup:** in the repository, Settings → Pages → Source → **GitHub Actions**. Do this before the first push of this version.

## Publish a note

1. Your shorthand is already in `notes/`: `shortex-light.sty`, `safecolours.sty` and your own macros in `shorthand.tex`. Add new macros there; every note can use them.
2. Put the note in `notes/` as one file, `notes/my-note.tex`. Images go in `notes/figures/` and are used with `\includegraphics{figures/my-plot.pdf}`; references go in `notes/refs.bib`.
3. Push. The page is `/notes/my-note.html`.

The `.tex` needs no changes. Title and date come from `\title` and `\date`; paths such as `\input{../../macros/shorthand}` are found by file name. You can also paste just the text and equations under a `\title{...}` and `\date{...}`, with no preamble: the shorthand is loaded for you.

In your shorthand `\[ ... \]` is a numbered `align` and `\( ... \)` an unnumbered one, on the web too. Use `$ ... $` for maths inside a sentence.

Optional comments at the top of a note:

    % tags: KV cache, LLM inference
    % summary: One or two sentences for the list of notes.
    % date: 2026-12-28
    % draft: true
    % unlisted: true

A draft is never published and only shows in the local preview. Tags become clickable filters on the notes page. An unlisted note is published, but only people with the link will find it. If `my-note.pdf` sits next to `my-note.tex`, the page links to it.

Works: equations, `align`, `\label`/`\eqref`/`\cref`, theorems, algorithms, tables, figures (PDF, PNG, JPG, SVG), TikZ, colour (`\textcolor`, `\color`, `\colorbox`, `\definecolor`), listings, minted, footnotes, BibTeX and basic biblatex. `notes/example.tex` shows most of it.

Known limits: `\boldsymbol` inside `\textbf{...}` loses its bold; EPS figures need converting to PDF; unusual packages may be ignored (the build says which).

## Everything else

- News: `content/news.yaml`
- Papers: `content/publications.yaml`, thumbnails in `static/img/pubs/`
- Intro, links, redirects: `content/site.yaml`
- CV: replace `static/pdfs/CV.pdf`
- Look: `static/style.css`, `templates/`

## Preview on your own computer

    brew install latexml poppler        # Ubuntu: see .github/workflows/site.yml
    pip install -r requirements.txt
    python build.py --serve             # http://localhost:8000, rebuilds when you save

Fonts (`static/fonts/`): Libertinus and IBM Plex Mono, SIL Open Font License; Latin Modern Math, GUST Font License.
