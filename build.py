#!/usr/bin/env python3
"""Builds the website into _site/.

    python build.py            build what the public will see
    python build.py --drafts   also build notes marked  % draft: true
    python build.py --serve    build with drafts, open a local preview, rebuild on save

Home page text, news and papers live in content/*.yaml.
Notes are ordinary LaTeX files in notes/; see README.md.
"""
import argparse
import datetime as dt
import functools
import hashlib
import html
import http.server
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import jinja2
import yaml
from bs4 import BeautifulSoup, NavigableString
from PIL import Image
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name
from pygments.util import ClassNotFound

import base64

ROOT = Path(__file__).resolve().parent
NOTES = ROOT / "notes"
CACHE = ROOT / ".cache"
LATEXML_DIR = ROOT / "latexml"
LATEX_TIMEOUT = 180  # seconds per note; a macro that calls itself would otherwise run forever


# ---------------------------------------------------------------- small helpers

def inline_markdown(text):
    """[label](url), **bold** and *italic* in the YAML files."""
    text = html.escape(str(text).strip(), quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{html.escape(m[2])}">{m[1]}</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)


def load_yaml(name):
    return yaml.safe_load((ROOT / "content" / name).read_text(encoding="utf-8"))


def parse_date(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%d %B %Y", "%d %B, %Y", "%b %d, %Y", "%d %b %Y",
                "%d.%m.%Y", "%B %Y", "%b %Y", "%Y-%m"):
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    return None


def git_date(path):
    """The day the file was first committed, or today for a file that is not committed yet."""
    try:
        out = subprocess.run(["git", "log", "--follow", "--diff-filter=A", "--format=%as", "--", str(path)],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        if out:
            return dt.date.fromisoformat(out[-1])
    except (OSError, subprocess.CalledProcessError):
        pass
    return dt.date.today()


# ---------------------------------------------------------------- finding notes

def read_tex(path):
    return path.read_text(encoding="utf-8", errors="replace")


def uncomment(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


def is_note(path):
    tex = uncomment(read_tex(path))
    return "\\begin{document}" in tex or "\\title" in tex


def find_notes():
    """Every notes/foo.tex is a note. Files without a \\title or a document body
    (your shorthand) are shared by all notes and not published. A note may also
    have a folder of its own, notes/foo/; folders without a note, such as
    notes/figures/, are shared too."""
    found = []
    for p in sorted(NOTES.iterdir()):
        if p.name.startswith((".", "_")):
            continue
        if p.is_dir():
            mains = [t for t in sorted(p.glob("*.tex")) if is_note(t)]
            if len(mains) > 1:
                same = [t for t in mains if t.stem in (p.name, "main")]
                mains = same or mains
            if mains:
                found.append((p.name, mains[0], p))
        elif p.suffix == ".tex" and is_note(p):
            found.append((p.stem, p, None))
    return found


def shared_folders():
    return [p for p in NOTES.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))
            and not any(is_note(t) for t in p.glob("*.tex"))]


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def read_meta(tex):
    """Optional '% key: value' comments anywhere above \\begin{document}."""
    head = tex.split("\\begin{document}")[0]
    keys = "tags|summary|draft|unlisted|date"
    meta = {k.lower(): v.strip() for k, v in re.findall(rf"^\s*%+\s*({keys})\s*:\s*(.+)$", head, re.M | re.I)}
    meta["tags"] = [t.strip() for t in meta.get("tags", "").split(",") if t.strip()]
    for flag in ("draft", "unlisted"):
        meta[flag] = meta.get(flag, "").lower() in ("true", "yes", "1")
    return meta


# ---------------------------------------------------------------- LaTeX -> HTML

class NoteError(Exception):
    pass


def prepare(main, folder, work):
    """Copy a note and the shared files into `work`, and fix what depends on
    where the note was originally written."""
    for shared in NOTES.iterdir():
        if shared.is_file() and shared.suffix in (".tex", ".sty", ".cls", ".bib", ".def"):
            shutil.copy(shared, work)
    for shared in shared_folders():
        shutil.copytree(shared, work / shared.name, dirs_exist_ok=True)
    if folder:
        shutil.copytree(folder, work, dirs_exist_ok=True)
    target = work / main.name

    # \input{../../latex/shorthand} -> \input{shorthand} when only the latter exists here
    def fix_path(m):
        def one(arg):
            arg = arg.strip()
            if "/" not in arg:
                return arg
            exts = ("", ".tex", ".sty", ".cls", ".bib")
            if not arg.startswith(("/", "~")) and any((work / (arg + e)).is_file() for e in exts):
                return arg
            base = arg.rsplit("/", 1)[-1]
            return base if any((work / (base + e)).is_file() for e in exts) else arg
        return m[1] + "{" + ",".join(one(a) for a in m[2].split(",")) + "}"

    pattern = re.compile(r"(\\(?:input|include|usepackage|RequirePackage|documentclass|bibliography|addbibresource)"
                         r"\s*(?:\[[^\]]*\])?\s*)\{([^{}]*)\}")
    for f in work.rglob("*"):
        if f.suffix in (".tex", ".sty"):
            tex = read_tex(f)
            tex = pattern.sub(fix_path, tex)
            tex = re.sub(r"\\begin\{minted\}(?:\[[^\]]*\])?\{(\w+)\}", r"\\begin{lstlisting}[language=\1]", tex)
            tex = tex.replace("\\end{minted}", "\\end{lstlisting}")
            f.write_text(tex, encoding="utf-8")

    # A bare note without a preamble gets one, with all shared shorthand loaded.
    tex = read_tex(target)
    if "\\begin{document}" not in uncomment(tex):
        shorthand = [f"\\usepackage{{{p.stem}}}" for p in sorted(NOTES.glob("*.sty"))]
        shorthand += [f"\\input{{{p.stem}}}" for p in sorted(NOTES.glob("*.tex")) if not is_note(p)]
        tex = ("\\documentclass{article}\n\\usepackage{amsmath,amssymb,amsthm,mathtools,bm,graphicx,hyperref}\n"
               + "\n".join(shorthand) + "\n\\begin{document}\n" + tex + "\n\\end{document}\n")

    # \[ a &= b \\ ... \] is an error in plain LaTeX. If no shorthand gives it a
    # meaning, read it as align*.
    everything = tex + "".join(read_tex(f) for f in work.glob("*.*") if f.suffix in (".tex", ".sty"))
    if not re.search(r"\\(?:def|let|\w*command|\w*Command)\s*\*?\{?\\\[", everything):
        def aligned(m):
            top = re.sub(r"\\begin\{(\w+\*?)\}.*?\\end\{\1\}", "", m[1], flags=re.S)
            return "\\begin{align*}" + m[1] + "\\end{align*}" if re.search(r"(?<!\\)&", top) else m[0]
        tex = re.sub(r"(?<!\\)\\\[(.*?)(?<!\\)\\\]", aligned, tex, flags=re.S)

    tex = extract_tikz(tex, work)
    target.write_text(tex, encoding="utf-8")
    return target


def extract_tikz(tex, work):
    """TikZ pictures are drawn by real LaTeX and included as SVG."""
    preamble, sep, body = tex.partition("\\begin{document}")
    pictures = []

    def grab(m):
        pictures.append(m[0])
        return f"\\includegraphics{{tikzfig{len(pictures) - 1}.pdf}}"

    body = re.sub(r"\\begin\{(tikzpicture|tikzcd)\}.*?\\end\{\1\}", grab, body, flags=re.S)
    if not pictures:
        return tex
    for i, pic in enumerate(pictures):
        name = f"tikzfig{i}"
        (work / f"{name}.tex").write_text(
            preamble + "\n\\usepackage[active,tightpage]{preview}\n\\setlength\\PreviewBorder{1pt}\n"
            "\\begin{document}\n\\begin{preview}\n" + pic + "\n\\end{preview}\n\\end{document}\n", encoding="utf-8")
        for _ in range(10):
            run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                                 cwd=work, capture_output=True, timeout=LATEX_TIMEOUT)
            # Fonts and helpers that this TeX lacks are rarely needed inside a drawing: go on without them.
            lacks = re.search(rb"File `([\w-]+)\.sty' not found", run.stdout)
            if not lacks:
                break
            pkg = lacks[1].decode()
            stub = {"dsfont": "\\newcommand{\\mathds}[1]{\\mathbb{#1}}", "bbm": "\\newcommand{\\mathbbm}[1]{\\mathbb{#1}}"}
            (work / f"{pkg}.sty").write_text(stub.get(pkg, "") + "\n")
        if not (work / f"{name}.pdf").exists():
            log = run.stdout.decode("utf-8", "replace")
            problem = "\n".join(re.findall(r"^!.*(?:\n.*){0,3}", log, re.M)[:3]) or log[-600:]
            raise NoteError(f"TikZ picture {i + 1} did not compile:\n{problem}")
    return preamble + sep + body


def run_latexml(target, work):
    common = [f"--path={LATEXML_DIR}", f"--path={work}"]
    steps = [
        ["latexml", *common, "--preload=website.sty", "--dest=out.xml", target.name],
        ["latexmlpost", *common, "--format=html5", "--pmml", "--nodefaultresources", "--nographicimages",
         "--nopictureimages", "--dest=out.html", "out.xml"],
    ]
    log = ""
    for cmd in steps:
        try:
            run = subprocess.run(cmd, cwd=work, capture_output=True, text=True, errors="replace",
                                 timeout=LATEX_TIMEOUT)
        except FileNotFoundError:
            sys.exit("LaTeXML is not installed. macOS: brew install latexml   Ubuntu: sudo apt install latexml")
        except subprocess.TimeoutExpired:
            raise NoteError(f"gave up after {LATEX_TIMEOUT}s. Is there a macro that calls itself?")
        log += run.stderr
    if not (work / "out.html").exists():
        raise NoteError("LaTeXML stopped:\n" + log[-1500:])
    undefined = {}
    for name, line in re.findall(r"Error:undefined:(\S+).*?(?:line (\d+)|\n)", log):
        undefined.setdefault(name, line)
    others = [e for e in re.findall(r"^Error:(?!undefined)(.*)$", log, re.M)]
    missing = re.findall(r"Warning?:missing_file:(\S+)", log)
    return undefined, others, missing


# ---------------------------------------------------------------- tidy the HTML

TEXTWIDTH = 433.62  # what LaTeXML believes \textwidth is, in pt


def convert_image(src, out_dir):
    """PDF -> SVG, large bitmaps -> WebP. Returns (file name, natural width in pt, aspect)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = slugify(src.stem)
    if src.suffix.lower() == ".pdf":
        out = out_dir / f"{stem}.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", "1", "-l", "1", str(src), str(out)], check=True)
        head = out.read_text(encoding="utf-8", errors="replace")[:600]
        w, h = (float(re.search(rf'\b{a}="([\d.]+)', head)[1]) for a in ("width", "height"))
        if out.stat().st_size > 1_500_000:  # e.g. scatter plots with 100k points
            out.unlink()
            subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile", "-f", "1", str(src),
                            str(out_dir / stem)], check=True)
            return f"{stem}.png", w, h / w
        return out.name, w, h / w
    if src.suffix.lower() == ".svg":
        shutil.copy(src, out_dir / f"{stem}.svg")
        head = src.read_text(encoding="utf-8", errors="replace")[:2000]
        box = re.search(r'viewBox="[\d.\-]+[ ,]+[\d.\-]+[ ,]+([\d.]+)[ ,]+([\d.]+)', head)
        w, h = (float(box[1]), float(box[2])) if box else (400, 300)
        return f"{stem}.svg", w * .75, h / w
    img = Image.open(src)
    w, h = img.size
    dpi = img.info.get("dpi", (72, 72))[0] or 72
    if w > 1000 or src.stat().st_size > 200_000:
        if w > 2000:
            img = img.resize((2000, round(h * 2000 / w)), Image.LANCZOS)
        out = out_dir / f"{stem}.webp"
        img.convert("RGBA" if "A" in img.getbands() else "RGB").save(out, quality=88, method=6)
    else:
        out = out_dir / f"{stem}{src.suffix.lower()}"
        shutil.copy(src, out)
    return out.name, w * 72 / dpi, h / w


def display_width(options, natural, aspect, tikz):
    opt = dict(o.split("=", 1) for o in (options or "").split(",") if "=" in o)
    pt = lambda k: float(re.match(r"[\d.]+", opt[k])[0]) if re.match(r"[\d.]+pt", opt.get(k, "")) else None
    if tikz:  # keep lettering in the drawing about as large as the text
        return f"{natural / 10.5:.1f}em"
    width = pt("width")
    if width is None and pt("height"):
        width = pt("height") / aspect
    if width is None:
        width = natural * float(opt.get("scale", 1))
    return f"{min(100, 100 * width / TEXTWIDTH):.0f}%"


def find_image(work, graphic, candidates):
    for c in [*(candidates or "").split(","), graphic]:
        for ext in ("", ".svg", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif"):
            p = work / (c + ext)
            if c and not p.is_file():  # figures/ may be left out of the path
                p = next((f / (Path(c).name + ext) for f in work.iterdir()
                          if f.is_dir() and (f / (Path(c).name + ext)).is_file()), p)
            if c and p.is_file() and p.suffix.lower() in (".svg", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif"):
                return p
    return None


def code_block(soup, text, language):
    try:
        lexer = get_lexer_by_name(language) if language else TextLexer()
    except ClassNotFound:
        lexer = TextLexer()
    return BeautifulSoup(highlight(text, lexer, HtmlFormatter(cssclass="code", wrapcode=True)), "html.parser")


def plain_text(node):
    node = BeautifulSoup(str(node), "html.parser")
    for junk in node.select("annotation, .ltx_note, .ltx_cite"):
        junk.decompose()
    text = re.sub(r"[\u2061-\u2064]", "", node.get_text())
    return re.sub(r"\s+", " ", text).strip()


def inner(node):
    return node.decode_contents().strip() if node else ""


# Pure LaTeX blue/red etc. are harsh on a screen; use the site's own versions.
COLOURS = {"#0000ff": "#2f55d4", "#ff0000": "#c8324f", "#00ff00": "#1d7f4e", "#ff00ff": "#a32fa0",
           "#00ffff": "#137c93", "#ff8000": "#b95c00", "#008000": "#1d7f4e",
           "#00e000": "#1d7f4e", "#ffff00": "#fff0a3"}


def clean(work, slug, assets):
    xml = BeautifulSoup((work / "out.xml").read_text(encoding="utf-8"), "xml")
    raw = (work / "out.html").read_text(encoding="utf-8")
    raw = re.sub(r"#[0-9A-Fa-f]{6}\b", lambda m: COLOURS.get(m[0].lower(), m[0]), raw)
    soup = BeautifulSoup(raw, "lxml")
    art = soup.select_one("article.ltx_document") or soup.select_one(".ltx_page_content")
    if art is None:
        raise NoteError("nothing came out of the conversion")
    art.name = "div"

    title = art.select_one("h1.ltx_title_document")
    out = {"title_html": inner(title), "title": plain_text(title) if title else ""}
    date = art.select_one(".ltx_dates")
    out["date"] = plain_text(date).strip("() ") if date else ""
    for sel in ("h1.ltx_title_document", ".ltx_authors", ".ltx_dates", ".ltx_TOC", "h6.ltx_title_abstract",
                ".ltx_bib_cited", ".ltx_pagination"):
        for el in art.select(sel):
            el.decompose()

    # figures
    info = {g.get("xml:id"): g for g in xml.find_all("graphics")}
    for img in art.select("img.ltx_graphics"):
        g = info.get(img.get("id"))
        src = g is not None and find_image(work, g.get("graphic", ""), g.get("candidates"))
        if not src:
            raise NoteError(f"image not found: {g.get('graphic') if g is not None else img.get('id')}")
        name, natural, aspect = convert_image(src, assets)
        tikz = src.name.startswith("tikzfig")
        panel = img.find_parent(class_="ltx_flex_cell")
        width = "100%" if panel else display_width(g.get("options"), natural, aspect, tikz)
        fig = img.find_parent("figure")
        cap = fig and fig.find("figcaption", recursive=False)
        img.attrs = {"src": f"{slug}/{name}", "alt": plain_text(cap) if cap else "", "loading": "lazy",
                     "style": f"width:{width};aspect-ratio:{1 / aspect:.4f}"}
        if not tikz and not img.find_parent("a"):
            img.wrap(soup.new_tag("a", href=f"{slug}/{name}", attrs={"class": "zoom"}))
    for el in art.select("[style]"):
        style = el["style"]
        if el.name == "img":
            continue
        style = re.sub(r"font-size:\s*[\d.]+%;?", "", style)
        style = re.sub(r"width:([\d.]+)pt", lambda m: f"width:{min(100, 100 * float(m[1]) / TEXTWIDTH):.1f}%", style)
        if style.strip():
            el["style"] = style
        else:
            del el["style"]

    # code
    for block in art.select("div.ltx_lstlisting"):
        data = block.select_one(".ltx_listing_data a")
        lang = next((c[len("ltx_lst_language_"):] for c in block["class"] if c.startswith("ltx_lst_language_")), "")
        text = base64.b64decode(data["href"].split(",", 1)[1]).decode("utf-8")
        block.replace_with(code_block(soup, text, lang.lower()))
    for block in art.select("pre.ltx_verbatim"):
        block.replace_with(code_block(soup, block.get_text().strip("\n"), ""))

    # footnotes go to the end, with links both ways
    notes = []
    for i, n in enumerate(art.select(".ltx_note.ltx_role_footnote"), 1):
        body = n.select_one(".ltx_note_content")
        for mark in body.select(":scope > .ltx_note_mark, :scope > .ltx_tag_note"):
            mark.decompose()
        notes.append(f'<li id="fn{i}">{inner(body)} <a href="#fnref{i}" aria-label="Back to text">↩</a></li>')
        ref = BeautifulSoup(f'<sup class="fnref" id="fnref{i}"><a href="#fn{i}">{i}</a></sup>', "html.parser")
        n.replace_with(ref)
    if notes:
        art.append(BeautifulSoup(f'<section class="footnotes"><h2>Footnotes</h2><ol>{"".join(notes)}</ol></section>',
                                 "html.parser"))

    for m in art.select("math"):
        tex_spacing(m)

    # wide things scroll on their own instead of stretching the page
    for t in art.select("table.ltx_eqn_table, table.ltx_tabular"):
        if t.find_parent(["td", "math"]):
            continue
        t.wrap(soup.new_tag("div", attrs={"class": "eq" if "ltx_eqn_table" in t["class"] else "tablewrap"}))

    # a full stop or comma after inline maths must not start a new line
    for m in art.select("math[display=inline]"):
        nxt = m.next_sibling
        if isinstance(nxt, NavigableString) and re.match(r"[.,;:)?!’'\-–]", nxt):
            run = re.match(r"[^\s]+", nxt)[0]
            if len(run) <= 12:
                nxt.replace_with(nxt[len(run):])
                keep = soup.new_tag("span", attrs={"class": "nb"})
                m.wrap(keep)
                keep.append(run)

    for b in art.select(".ltx_bibitem"):  # LaTeXML leaves a comma where "Cited by" was
        texts = [t for t in b.find_all(string=True) if t.strip()]
        if texts and texts[-1].rstrip().endswith(","):
            texts[-1].replace_with(texts[-1].rstrip()[:-1] + ".")

    # a note that starts at a subsubsection would be numbered 0.0.1
    for tag in art.select(".ltx_title > .ltx_tag"):
        if tag.get_text().strip().startswith("0."):
            tag.decompose()

    # contents list
    toc = []
    for h in art.select("h2.ltx_title, h3.ltx_title"):
        sec = h.find_parent("section")
        if sec is None or not sec.get("id"):
            continue
        h["class"] = ["heading"]
        toc.append({"id": sec["id"], "level": int(h.name[1]), "html": re.sub(r'\sid="[^"]*"', "", inner(h))})
    out["toc"] = toc if len(toc) > 2 else []

    first = art.select_one(".ltx_abstract .ltx_p") or art.select_one("p.ltx_p")
    text = plain_text(first) if first else ""
    if len(text) > 240:
        cut = text[:240]
        text = cut[:cut.rfind(". ") + 1] if ". " in cut[80:] else cut.rsplit(" ", 1)[0] + "…"
    out["summary"] = text
    for a in art.select("a[title]"):
        del a["title"]
    out["html"] = str(art)
    out["words"] = len(plain_text(art).split())
    return out


def tex_spacing(math):
    """MathML spaces operators the same everywhere; TeX closes them up in sub- and superscripts."""
    # nicefrac: LaTeXML's version falls apart in browsers
    for row in math.find_all("mrow"):
        kids = row.find_all(True, recursive=False)
        if len(kids) == 3 and kids[1].name == "mpadded" and kids[1].get_text().strip() == "/":
            top, slash, bottom = kids[0].find(True) or kids[0], kids[1].find("mo"), kids[2]
            slash.attrs = {k: v for k, v in slash.attrs.items() if k.startswith("mathc")}
            slash.attrs.update(lspace="0em", rspace="0em", stretchy="false")
            kids[1].replace_with(slash)
            if row.find_parent(["msub", "msup", "msubsup"]):  # already small: plain 1/2
                for part in (top, bottom):
                    for el in [part, *part.find_all(True)]:
                        del el["mathsize"]
                kids[0].replace_with(top)
    for el in math.select('[mathvariant="bold"]'):  # browsers only know bold as separate characters
        if el.string:
            el.string = "".join(chr(ord(c) - 48 + 0x1D7CE) if c.isascii() and c.isdigit() else
                                chr(ord(c) - 65 + 0x1D400) if "A" <= c <= "Z" else
                                chr(ord(c) - 97 + 0x1D41A) if "a" <= c <= "z" else c for c in el.string)
            del el["mathvariant"]
    for mo in math.find_all("mo"):
        sign = mo.get_text().strip()
        if sign == "\u2223":
            mo["lspace"] = mo["rspace"] = "0.278em"
        elif mo.get("stretchy") != "false" and sign in ("(", "[", "{", ")", "]", "}"):
            mo["class"] = "open" if sign in "([{" else "close"
    scripts = {"msub": 1, "msup": 1, "msubsup": 1, "munder": 1, "mover": 1, "munderover": 1}
    for node in math.find_all(scripts.keys()):
        for part in node.find_all(True, recursive=False)[1:]:
            for mo in ([part] if part.name == "mo" else []) + part.find_all("mo"):
                if mo.get_text().strip() in ("+", "\u2212", "=", "\u00d7", "\u2264", "\u2265", "<", ">", "\u2208", "\u22c5",
                                             "\u2217", "\u2192", "\u2223", "|", "/", "\u2260", ","):
                    mo["lspace"] = "0em"
                    mo["rspace"] = "0em" if mo.get_text().strip() != "," else "0.05em"
    # "log p" keeps its thin space even where LaTeXML could not work out the grammar
    for mi in math.find_all("mi"):
        after = mi.find_next_sibling()
        if (re.fullmatch(r"[A-Za-z]{2,}", mi.get_text()) and after is not None and after.name in ("mi", "msub", "msup", "msubsup")):
            mi.insert_after(BeautifulSoup('<mspace width="0.167em"></mspace>', "html.parser"))
    # one highlight behind the whole expression, not one per symbol
    for row in reversed(math.find_all(["mrow", "msub", "msup", "msubsup", "mfrac"])):
        kids = row.find_all(True, recursive=False)
        shades = {k.get("mathbackground") for k in kids if k.name != "mspace"}
        if len(shades) == 1 and None not in shades:
            row["mathbackground"] = shades.pop()
            for k in kids:
                del k["mathbackground"]
    for mo in math.find_all("mo"):
        if mo.get_text().strip() == "," and not mo.get("rspace"):
            mo["rspace"] = "0.24em"


def fingerprint(main, folder):
    h = hashlib.sha256(Path(__file__).read_bytes())
    files = [p for p in (folder.rglob("*") if folder else [main]) if p.is_file()]
    files += [p for p in NOTES.iterdir() if p.is_file() and p.suffix != ".tex" or p.is_file() and not is_note(p)]
    files += list(LATEXML_DIR.iterdir())
    tex = read_tex(main)
    files += [p for d in shared_folders() for p in d.rglob("*") if p.is_file() and p.stem in tex]
    for p in sorted(set(files)):
        h.update(p.name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:20]


def convert_note(name, main, folder):
    """Returns the converted note, from the cache when nothing changed."""
    slug = slugify(name)
    cached = CACHE / f"{slug}-{fingerprint(main, folder)}"
    if not (cached / "note.json").exists():
        for old in CACHE.glob(f"{slug}-*"):
            if re.fullmatch(re.escape(slug) + r"-[0-9a-f]{20}", old.name):
                shutil.rmtree(old)
        cached.mkdir(parents=True)
        print(f"  converting {main.relative_to(ROOT)}")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                target = prepare(main, folder, work)
                undefined, others, missing = run_latexml(target, work)
                note = clean(work, slug, cached / "assets")
                note.update(undefined=undefined, others=others, missing=missing)
        except BaseException:
            shutil.rmtree(cached)
            raise
        (cached / "note.json").write_text(json.dumps(note), encoding="utf-8")
    note = json.loads((cached / "note.json").read_text(encoding="utf-8"))
    note.update(slug=slug, assets=cached / "assets", source=main)

    tex = read_tex(main)
    meta = read_meta(tex)
    has_today = re.search(r"\\date\s*\{[^}]*\\today", uncomment(tex))
    note["date"] = (parse_date(meta.get("date", "")) or (None if has_today else parse_date(note["date"]))
                    or git_date(main))
    note["summary"] = meta.get("summary") or note["summary"]
    note.update(tags=meta["tags"], draft=meta["draft"], unlisted=meta["unlisted"])
    note["title"] = note["title"] or name.replace("-", " ").replace("_", " ").capitalize()
    note["title_html"] = note["title_html"] or html.escape(note["title"])
    pdf = main.with_suffix(".pdf")
    note["pdf"] = pdf if pdf.exists() else None
    note["minutes"] = max(1, round(note["words"] / 200))
    return note


# ---------------------------------------------------------------- the site

def build(out, drafts=False):
    site = load_yaml("site.yaml")
    site["about"] = [inline_markdown(p) for p in site["about"].strip().split("\n\n")]
    news = [{"date": n["date"], "html": inline_markdown(n["text"])} for n in load_yaml("news.yaml")]
    papers = load_yaml("publications.yaml")
    for p in papers:
        p["authors_html"] = inline_markdown(p["authors"].replace(site["name"], f"**{site['name']}**"))
        w, h = Image.open(ROOT / "static" / p["image"]).size
        p["ratio"] = w / h

    problems, notes = [], []
    for name, main, folder in find_notes():
        if read_meta(read_tex(main))["draft"] and not drafts:
            continue
        try:
            note = convert_note(name, main, folder)
        except NoteError as e:
            problems.append(f"{main.relative_to(ROOT)}: {e}")
            continue
        for macro, line in note["undefined"].items():
            at = f" (line {line})" if line else ""
            problems.append(f"{main.relative_to(ROOT)}{at}: {macro} is not defined. "
                            "Is it in your shorthand file in notes/, or from a package LaTeXML does not know?")
        for e in note["others"][:5]:
            print(f"  note: {main.name}: LaTeX complained: {e[:200]}")
        for m in note["missing"]:
            print(f"  note: {main.name}: package or file {m} is unknown to LaTeXML and was ignored")
        notes.append(note)
    notes.sort(key=lambda n: (n["date"], n["slug"]), reverse=True)
    listed = [n for n in notes if not n["unlisted"]]

    # "KV cache" and "KV Cache" are one tag; the first spelling found is shown
    tags = {}
    for n in listed:
        for t in n["tags"]:
            tags.setdefault(slugify(t), {"name": t, "slug": slugify(t), "count": 0})["count"] += 1
    for n in notes:
        n["tags"] = [tags.get(slugify(t), {"name": t}) for t in n["tags"]]
    tags = sorted(tags.values(), key=lambda t: (-t["count"], t["name"].lower()))

    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "static", out)
    (out / ".nojekyll").write_text("")

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "templates"), autoescape=True,
                             trim_blocks=True, lstrip_blocks=True)
    env.filters["day"] = lambda d: f"{d.day} {d:%B %Y}"
    env.filters["md"] = inline_markdown
    version = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "static").glob("*.*s")))).hexdigest()[:8]
    shared = dict(site=site, version=version, year=dt.date.today().year)

    def page(template, path, **kw):
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        kw.setdefault("root", "../" * path.count("/"))
        target.write_text(env.get_template(template).render(path=path, **shared, **kw), encoding="utf-8")

    page("home.html", "index.html", news=news, papers=papers, notes=listed)
    page("notes.html", "notes/index.html", notes=listed, tags=tags)
    page("404.html", "404.html", root="/")
    for n in notes:
        if n["assets"].exists():
            shutil.copytree(n["assets"], out / "notes" / n["slug"])
        if n["pdf"]:
            shutil.copy(n["pdf"], out / "notes" / f"{n['slug']}.pdf")
        # neighbours by date: older on the left, newer on the right (unlisted notes stand alone)
        i = next((k for k, m in enumerate(listed) if m is n), None)
        older = listed[i + 1] if i is not None and i + 1 < len(listed) else None
        newer = listed[i - 1] if i else None
        page("note.html", f"notes/{n['slug']}.html", note=n, older=older, newer=newer)
    for old, new in (site.get("redirects") or {}).items():
        page("redirect.html", old.lstrip("/"), to="../" * old.lstrip("/").count("/") + new.lstrip("/"), new=new)
    urls = ["", "notes/", *(f"notes/{n['slug']}.html" for n in listed)]
    (out / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        + "".join(f"<url><loc>{site['url']}/{u}</loc></url>" for u in urls) + "</urlset>\n", encoding="utf-8")
    print(f"{len(notes)} notes, {len(news)} news items, {len(papers)} papers -> {out.name}/")
    return problems


def report(problems):
    for p in problems:
        print(f"\nPROBLEM  {p}", file=sys.stderr)


def snapshot():
    skip = {"_site", ".cache", ".git"}
    return {p: p.stat().st_mtime for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.relative_to(ROOT).parts)}


def serve(out, port):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
    handler.func.log_message = lambda *a: None
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Preview at http://localhost:{port}  (Ctrl-C to stop)")
    seen = snapshot()
    try:
        while True:
            time.sleep(1)
            now = snapshot()
            if now != seen:
                seen = now
                try:
                    report(build(out, drafts=True))
                except Exception as e:  # keep the preview alive while you are typing
                    print(f"PROBLEM  {e}", file=sys.stderr)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    args = ap.parse_args()
    problems = build(args.out, drafts=args.drafts or args.serve)
    report(problems)
    if args.serve:
        serve(args.out, args.port)
    elif problems:
        sys.exit(1)
