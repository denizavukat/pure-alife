#!/usr/bin/env python3
r"""
make_docx.py - convert this LaTeX report to a Word document (MGCF_report.docx).

No pandoc or python-docx needed: the .docx is written directly as Office Open XML.
  * text, headings, lists, experiment cards, tables and cross-references are converted
    to native Word content; result numbers come from numbers.tex, references from main.aux;
  * TikZ/pgfplots figures and display equations are rendered by LaTeX itself
    (preview package -> _word/imgs.pdf -> PNG with pdftoppm) and embedded as images;
  * notebook PNG figures are embedded directly.

Run after main.tex has been compiled (main.aux must be current):
    latexmk -pdf main.tex && python make_docx.py
Set FINAL = True to drop the red TODO / blue status notes, as \finaltrue does.
"""
import datetime, glob, os, re, struct, subprocess, zipfile
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "_word")
OUT = os.path.join(HERE, "MGCF_report.docx")
FINAL = False
DPI = 220
TEXT_W_TW = 9072                      # A4 minus 2 x 2.5 cm, in twips
TEXT_W_EMU = 5760000                  # same, in EMU
TW_PER_CM = 567

# ====================================================================== sources
def read(p):
    with open(os.path.join(HERE, p), encoding="utf-8") as f:
        return f.read()

def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", l) for l in s.split("\n"))

def expand_inputs(s):
    s = re.sub(r"\\csname @@input\\endcsname\s*(\S+)", lambda m: strip_comments(read(m.group(1))), s)
    return re.sub(r"\\input\{([^}]*)\}",
                  lambda m: "" if m.group(1) == "preamble" else expand_inputs(strip_comments(read(m.group(1) + ".tex"))), s)

NUM = {}
for m in re.finditer(r"\\defres\{([^}]*)\}\{([^}]*)\}\{(.*)\}\s*$", read("numbers.tex"), re.M):
    NUM[(m.group(1), m.group(2))] = m.group(3)

LAB = {}
for m in re.finditer(r"\\newlabel\{([^}]*)@cref\}\{\{\[([a-z]+)\]\[[^\]]*\]\[[^\]]*\]([^}]*)\}", read("main.aux")):
    LAB[m.group(1)] = (m.group(2), m.group(3))
REFNAME = dict(section=("Section", "Sections"), subsection=("Section", "Sections"),
               appendix=("Appendix", "Appendices"), subappendix=("Appendix", "Appendices"),
               figure=("Figure", "Figures"), table=("Table", "Tables"), equation=("Equation", "Equations"))

def cref(labels):
    labels = [l.strip() for l in labels.split(",")]
    items = [LAB.get(l, ("?", "??")) for l in labels]
    nums = [f"({n})" if t == "equation" else n for t, n in items]
    t = items[0][0]
    name = REFNAME.get(t, ("", ""))[0 if len(nums) == 1 else 1]
    joined = nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + " and " + nums[-1]
    return (name + " " + joined).strip()

# ====================================================================== helpers
def group(s, i):
    """s[i] == '{' -> (content, index after the closing brace)."""
    assert s[i] == "{", s[i:i + 40]
    d = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "\\":
            continue
        if c == "{" and s[j - 1] != "\\":
            d += 1
        elif c == "}" and s[j - 1] != "\\":
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced: " + s[i:i + 60])

def skip_ws(s, i):
    while i < len(s) and s[i] in " \t\n":
        i += 1
    return i

def opt(s, i):
    """optional [..] argument at i -> (content or None, new index)."""
    j = skip_ws(s, i)
    if j < len(s) and s[j] == "[":
        d = 0
        for k in range(j, len(s)):
            if s[k] == "[":
                d += 1
            elif s[k] == "]":
                d -= 1
                if d == 0:
                    return s[j + 1:k], k + 1
    return None, i

def arg(s, i):
    """mandatory argument: {group} or a single token."""
    i = skip_ws(s, i)
    if s[i] == "{":
        return group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1

def find_env(s, i):
    """s[i:] starts with \\begin{name} -> (name, body, index after \\end{name})."""
    m = re.match(r"\\begin\{([^}]*)\}", s[i:])
    name = m.group(1)
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    d, j = 0, i
    for mm in pat.finditer(s, i):
        d += 1 if mm.group(1) == "begin" else -1
        if d == 0:
            return name, s[i + len(m.group(0)):mm.start()], mm.end()
    raise ValueError("unclosed env " + name)

def split_top(s, sep):
    """split at sep where brace depth is 0; escaped characters (\\&) never split."""
    out, d, last, i = [], 0, 0, 0
    while i < len(s):
        if d == 0 and s.startswith(sep, i):
            out.append(s[last:i]); i += len(sep); last = i
            continue
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            d += 1
        elif c == "}":
            d -= 1
        i += 1
    out.append(s[last:])
    return out

# ====================================================================== inline
COLORS = {"red": "C00000", "red!70!black": "A31515", "blue!60!black": "1F4E99", "green!50!black": "2E7D32",
          "orange!80!black": "C77700", "cI": "7F7F7F", "cII": "2A7AB9", "cIII": "D1495B"}
GREEK = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ϵ", varepsilon="ε", zeta="ζ", eta="η",
             theta="θ", kappa="κ", lambda_="λ", mu="μ", nu="ν", xi="ξ", pi="π", rho="ρ", sigma="σ", tau="τ",
             phi="ϕ", varphi="φ", chi="χ", psi="ψ", omega="ω", Gamma="Γ", Delta="Δ", Theta="Θ", Lambda="Λ",
             Sigma="Σ", Phi="Φ", Psi="Ψ", Omega="Ω")
GREEK["lambda"] = "λ"
MATHSYM = dict(partial="∂", nabla="∇", infty="∞", propto="∝", approx="≈", sim="∼", le="≤", leq="≤", ge="≥",
               geq="≥", ne="≠", neq="≠", pm="±", times="×", cdot="·", to="→", rightarrow="→", leftarrow="←",
               ast="∗", dots="…", ldots="…", cdots="⋯", langle="⟨", rangle="⟩", lVert="‖", rVert="‖", Vert="‖",
               mid="|", equiv="≡", sum="∑", prod="∏", int="∫", forall="∀", exists="∃", cup="∪", cap="∩", subset="⊂", circ="∘", quad="  ", qquad="    ", **GREEK)
MATHFUN = {"ln", "arg", "exp", "max", "min", "log", "sin", "cos"}
TEXTSYM = {"S": "§", "ldots": "…", "dots": "…", "TI": "Type I", "TII": "Type II", "TIII": "Type III",
           "LaTeX": "LaTeX", "textbackslash": "\\"}
IGNORE = {"centering", "small", "footnotesize", "scriptsize", "normalsize", "large", "Large", "noindent", "par",
          "hfill", "raggedright", "normalfont", "arraybackslash", "protect", "relax", "tiny", "displaystyle"}

NOARG = set(TEXTSYM) | IGNORE | {"AUTHOR", "xhat", "nseeds", "today", "yes", "partly", "no", "bfseries", "itshape",
                                  "sffamily", "ttfamily"}

class Inline:
    def conv(self, s, fmt=None):
        fmt = dict(fmt or {})
        runs, i, n = [], 0, len(s)
        def add(t, f=None):
            if t:
                runs.append((t, dict(f if f is not None else fmt)))
        while i < n:
            c = s[i]
            if c == "\\":
                m = re.match(r"\\([A-Za-z]+)\*?|\\(.)", s[i:], re.S)
                i += len(m.group(0))
                if m.group(2) is not None:
                    ch = m.group(2)
                    if ch == "\\":
                        _, i = opt(s, i); runs.append(("\n", dict(fmt)))
                    elif ch in ",;":
                        add("\u2009")
                    elif ch in " \n":
                        add(" ")
                    elif ch in "%&_#${}":
                        add(ch)
                    continue
                name = m.group(1)
                i = self.command(name, s, i, fmt, runs)
            elif c == "{":
                body, i = group(s, i)
                runs += self.conv(body, fmt)
            elif c == "$":
                j = i + 1
                while s[j] != "$" or s[j - 1] == "\\":
                    j += 1
                runs += self.math(s[i + 1:j], fmt)
                i = j + 1
            elif c == "~":
                add("\u00a0"); i += 1
            elif s.startswith("---", i):
                add("—"); i += 3
            elif s.startswith("--", i):
                add("–"); i += 2
            elif s.startswith("``", i):
                add("“"); i += 2
            elif s.startswith("''", i):
                add("”"); i += 2
            elif c == "`":
                add("‘"); i += 1
            elif c == "'":
                add("’"); i += 1
            elif c in " \t\n":
                add(" "); i = skip_ws(s, i)
            else:
                j = i
                while j < n and s[j] not in "\\{}$~-` \t\n'":
                    j += 1
                if j == i:
                    j = i + 1
                add(s[i:j]); i = j
        return runs

    def command(self, name, s, i, fmt, runs):
        def a():
            nonlocal i
            v, i = arg(s, i)
            return v
        def put(rs):
            runs.extend(rs)
        if name in ("textbf",):
            put(self.conv(a(), dict(fmt, b=True)))
        elif name in ("emph", "textit"):
            put(self.conv(a(), dict(fmt, i=not fmt.get("i"))))
        elif name == "texttt":
            put(self.conv(a(), dict(fmt, tt=True)))
        elif name in ("text", "mbox", "textrm", "textsf", "textnormal"):
            put(self.conv(a(), fmt))
        elif name == "textcolor":
            col = a(); put(self.conv(a(), dict(fmt, color=COLORS.get(col, "000000"))))
        elif name == "color":
            fmt["color"] = COLORS.get(a(), "000000")
        elif name == "bfseries":
            fmt["b"] = True
        elif name == "itshape":
            fmt["i"] = True
        elif name in ("sffamily", "ttfamily"):
            pass
        elif name in ("cref", "Cref"):
            put(self.conv(cref(a()), fmt))
        elif name == "ref":
            put(self.conv(LAB.get(a(), ("", "??"))[1], fmt))
        elif name in ("label", "vspace", "hspace", "counterwithin", "setlength", "addlegendentry"):
            if name in ("counterwithin", "setlength"):
                a()
            a()
        elif name in ("res", "resci", "ressd", "resn", "respct", "nseeds"):
            key = "meta/all/n-seeds-max" if name == "nseeds" else a()
            def g(f):
                return NUM.get((key, f))
            mean = g("mean")
            if mean is None:
                put([("??", dict(fmt, b=True, color="C00000"))])
            elif name == "resci" and g("lo") is not None:
                put(self.conv(f"{mean} [{g('lo')}, {g('hi')}]", fmt))
            elif name == "ressd" and g("sd") is not None:
                put(self.conv(f"{mean} ± {g('sd')}", fmt))
            elif name == "resn":
                put(self.conv(g("n") or "??", fmt))
            elif name == "respct":
                put(self.conv(g("pct") or "??", fmt))
            else:
                put(self.conv(mean, fmt))
        elif name == "AUTHOR":
            put([("[Author names]", dict(fmt, color="C00000"))])
        elif name in ("yes", "partly", "no"):
            sym, col = {"yes": ("✓", "2E7D32"), "partly": ("~", "C77700"), "no": ("✗", "A31515")}[name]
            put([(sym, dict(fmt, color=col, b=True, font="Segoe UI Symbol"))])
        elif name == "xhat":
            put(self.math(r"\xhat", fmt))
        elif name in ("todo", "note"):
            body = a()
            if not FINAL:
                f2 = dict(fmt, color="A31515" if name == "todo" else "1F4E99", sz=18, i=False)
                put([("[TODO: " if name == "todo" else "[", f2)] + self.conv(body, f2) + [("]", f2)])
        elif name == "footnote":
            put([(" (", fmt)] + self.conv(a(), fmt) + [(")", fmt)])
        elif name == "detokenize":
            put([(a(), fmt)])
        elif name == "today":
            put([(datetime.date.today().strftime("%-d %B %Y"), fmt)])
        elif name == "url":
            put([(a(), dict(fmt, tt=True))])
        elif name in TEXTSYM:
            put([(TEXTSYM[name], fmt)])
        elif name in IGNORE:
            pass
        else:                                        # unknown: drop the command, keep its arguments
            pass
        if name in NOARG:              # TeX: a control word swallows the spaces after it ("\TI\ " keeps one)
            i = skip_ws(s, i)
        return i

    # ---------------------------------------------------------------- math
    def math(self, s, fmt):
        base = dict(fmt, font="Cambria Math")
        return self._m(s, base, upright=False)

    def _m(self, s, f, upright):
        runs, i, n = [], 0, len(s)
        def add(t, ff=None, it=False):
            ff = dict(ff or f)
            if it and not upright:
                ff["i"] = True
            runs.append((t, ff))
        while i < n:
            c = s[i]
            if c in " \n\t":
                i += 1
            elif c in "_^":
                tok, i = arg(s, i + 1)
                if c == "^" and tok == r"\circ":
                    add("°"); continue
                if c == "^" and tok == r"\ast":
                    add("*", dict(f, vert="superscript")); continue
                runs += self._m(tok, dict(f, vert="subscript" if c == "_" else "superscript", sz=f.get("sz")), upright)
            elif c == "{":
                body, i = group(s, i)
                runs += self._m(body, f, upright)
            elif c == "\\":
                m = re.match(r"\\([A-Za-z]+)|\\(.)", s[i:], re.S)
                i += len(m.group(0))
                if m.group(2) is not None:
                    ch = m.group(2)
                    if ch in ",;:":
                        add("\u2009")
                    elif ch == "!":
                        pass
                    elif ch == " ":
                        add(" ")
                    elif ch == "|":
                        add("‖")
                    elif ch == "\\":
                        add(" ")
                    else:
                        add(ch)
                    continue
                name = m.group(1)
                if name in MATHSYM:
                    add(MATHSYM[name])
                elif name in MATHFUN:
                    add(name)
                elif name in ("mathbf", "vect", "boldsymbol", "bm"):
                    tok, i = arg(s, i); runs += self._m(tok, dict(f, b=True), upright)
                elif name in ("mathrm", "operatorname", "textrm", "mathsf"):
                    tok, i = arg(s, i); runs += self._m(tok, f, True)
                elif name in ("text", "mbox", "textit", "emph", "texttt"):
                    tok, i = arg(s, i)
                    runs += Inline().conv(tok, {k: v for k, v in f.items() if k != "font"})
                elif name == "mathit":
                    tok, i = arg(s, i); runs += self._m(tok, f, False)
                elif name == "mathbb":
                    tok, i = arg(s, i); add({"1": "𝟙", "R": "ℝ", "N": "ℕ"}.get(tok, tok))
                elif name in ("hat", "bar", "tilde", "dot", "vec"):
                    tok, i = arg(s, i)
                    inner = self._m(tok, f, upright)
                    mark = {"hat": "\u0302", "bar": "\u0304", "tilde": "\u0303", "dot": "\u0307", "vec": "\u20d7"}[name]
                    if inner:
                        t, ff = inner[-1]; inner[-1] = (t + mark, ff)
                    runs += inner
                elif name == "frac":
                    a1, i = arg(s, i); a2, i = arg(s, i)
                    wrap = lambda x: x if re.fullmatch(r"\s*([A-Za-z0-9.]+|\\[A-Za-z]+)\s*", x) else "(" + x + ")"
                    runs += self._m(wrap(a1), f, upright); add("/"); runs += self._m(wrap(a2), f, upright)
                elif name == "sqrt":
                    a1, i = arg(s, i); add("√("); runs += self._m(a1, f, upright); add(")")
                elif name in ("underbrace", "overbrace"):
                    a1, i = arg(s, i)
                    j = skip_ws(s, i)
                    if j < n and s[j] in "_^":
                        _, i = arg(s, j + 1)
                    runs += self._m(a1, f, upright)
                elif name in ("left", "right", "bigl", "bigr", "Bigl", "Bigr", "big", "Big", "biggl", "biggr"):
                    pass
                elif name == "xhat":
                    add("x\u0302", dict(f, b=True))
                elif name in ("TI", "TII", "TIII"):
                    add(TEXTSYM[name])
                elif name in ("res", "resci", "ressd", "resn"):
                    tok, i = arg(s, i)
                    runs += Inline().conv("\\" + name + "{" + tok + "}", {k: v for k, v in f.items() if k != "font"})
                elif name in ("displaystyle", "limits", "nolimits"):
                    pass
                else:
                    add(name)
            elif c.isalpha():
                add(c, it=True); i += 1
            elif c == "'":
                add("′"); i += 1
            elif c == "-":
                add("−"); i += 1
            elif c == "~":
                add("\u00a0"); i += 1
            else:
                add(c); i += 1
        return runs

INL = Inline()

def clean_runs(runs):
    """merge adjacent runs with equal format, collapse spaces."""
    out = []
    for t, f in runs:
        if out and out[-1][1] == f:
            out[-1] = (out[-1][0] + t, f)
        else:
            out.append((t, f))
    res = []
    for t, f in out:
        t = re.sub(r" {2,}", " ", t) if not f.get("tt") else t
        res.append((t, f))
    # strip leading / trailing whitespace of the paragraph
    while res and not res[0][0].strip(" "):
        res.pop(0)
    while res and not res[-1][0].strip(" "):
        res.pop()
    if res:
        res[0] = (res[0][0].lstrip(" "), res[0][1])
        res[-1] = (res[-1][0].rstrip(" "), res[-1][1])
    # no double spaces across run boundaries
    for k in range(1, len(res)):
        if res[k - 1][0].endswith(" ") and res[k][0].startswith(" "):
            res[k] = (res[k][0].lstrip(" "), res[k][1])
    return [(t, f) for t, f in res if t]

def plain(runs):
    return "".join(t for t, _ in runs)

# ====================================================================== blocks
class Doc:
    def __init__(self):
        self.blocks = []           # ('p', runs, props) | ('img', items, props) | ('tbl', ...) | ('pb',) | ('toc',)
        self.images = []           # LaTeX snippets to render: (kind, source)
        self.sec = 0; self.sub = 0; self.appendix = False
        self.headings = []

    # ---------------------------------------------------------------- driver
    def parse(self, text, ind=0, size=None):
        buf, i, n = [], 0, len(text)
        def flush():
            s = "".join(buf).strip()
            buf.clear()
            if s:
                runs = clean_runs(INL.conv(s, {"sz": size} if size else {}))
                if plain(runs).strip():
                    self.blocks.append(("p", runs, dict(ind=ind)))
        while i < n:
            if text.startswith("\\begin{", i):
                flush()
                name, body, i = find_env(text, i)
                self.env(name, body, ind, size)
                continue
            m = re.match(r"\\(section|subsection|subsubsection)\*?\{", text[i:])
            if m:
                flush()
                title, i = group(text, i + len(m.group(0)) - 1)
                self.heading(m.group(1), title)
                continue
            if text.startswith("\\paragraph{", i):
                flush()
                title, i = group(text, i + len("\\paragraph"))
                buf.append("\\textbf{" + title + "} ")
                i = skip_ws(text, i)
                continue
            if text.startswith("\\[", i) and (i == 0 or text[i - 1] != "\\"):
                flush()
                j = text.index("\\]", i)
                self.image_block("math", text[i + 2:j])
                i = j + 2
                continue
            m = re.match(r"\\(clearpage|newpage|appendix|maketitle|tableofcontents)\b", text[i:])
            if m:
                flush()
                w = m.group(1)
                if w in ("clearpage", "newpage"):
                    if not (self.blocks and self.blocks[-1][0] == "pb"):
                        self.blocks.append(("pb",))
                elif w == "appendix":
                    self.appendix = True; self.sec = 0
                elif w == "maketitle":
                    self.blocks.append(("title",))
                elif w == "tableofcontents":
                    self.blocks.append(("toc",))
                i += len(m.group(0))
                continue
            if text[i] == "\n" and re.match(r"\n[ \t]*\n", text[i:]):
                flush(); i = skip_ws(text, i); continue
            buf.append(text[i]); i += 1
        flush()

    def heading(self, kind, title):
        runs = clean_runs(INL.conv(title))
        if kind == "section":
            self.sec += 1; self.sub = 0
            num = chr(64 + self.sec) if self.appendix else str(self.sec)
            lvl = 1
        else:
            self.sub += 1
            num = (chr(64 + self.sec) if self.appendix else str(self.sec)) + f".{self.sub}"
            lvl = 2
        self.headings.append((lvl, num, plain(runs)))
        self.blocks.append(("h", lvl, num, runs))

    # ---------------------------------------------------------------- environments
    def env(self, name, body, ind, size):
        if name in ("itemize", "enumerate", "description", "card"):
            self.listenv(name, body, ind, size)
        elif name == "figure":
            self.figure(body)
        elif name == "table":
            self.table_env(body, ind)
        elif name == "center":
            if "\\begin{tabular" in body:
                self.table_env(body, ind)
            else:
                self.parse(body, ind, size)
        elif name in ("tabular", "tabularx"):
            self.tabular(name, body, self.size_of(body) or size or 20)
        elif name == "verbatim":
            self.blocks.append(("code", body.strip("\n").split("\n")))
        elif name in ("equation", "equation*", "align", "align*"):
            lab = re.search(r"\\label\{([^}]*)\}", body)
            src = re.sub(r"\n\s*\n", "\n", re.sub(r"\\label\{[^}]*\}", "", body)).strip()
            tag = LAB.get(lab.group(1), ("", ""))[1] if lab else None
            self.image_block("math", src, tag)
        elif name == "tikzpicture":
            self.image_block("tikz", "\\begin{tikzpicture}" + body + "\\end{tikzpicture}")
        elif name == "document":
            self.parse(body, ind, size)
        else:
            _, body2 = opt(body, 0)
            self.parse(body if body2 is None else body[body2:], ind, size)

    def listenv(self, name, body, ind, size):
        items, d, last, i = [], 0, None, 0
        for m in re.finditer(r"\\begin\{[^}]*\}|\\end\{[^}]*\}|\\item\b", body):
            t = m.group(0)
            if t.startswith("\\begin"):
                d += 1
            elif t.startswith("\\end"):
                d -= 1
            elif d == 0:
                if last is not None:
                    items.append(body[last:m.start()])
                last = m.end()
        if last is not None:
            items.append(body[last:])
        step = {"itemize": 360, "enumerate": 400, "description": 1360, "card": 1360}[name]
        level = ind // 360
        for k, it in enumerate(items):
            label, j = opt(it, 0)
            content = it[j:] if label is not None else it
            if name == "itemize":
                lab_runs = [("•" if level % 2 == 0 else "–", {})]
            elif name == "enumerate":
                lab_runs = [(f"{k + 1}.", {})]
            else:
                lab_runs = [(t, dict(f, b=True)) for t, f in clean_runs(INL.conv(label or ""))]
            start = len(self.blocks)
            self.parse(content, ind + step, size)
            first = None
            for q in range(start, len(self.blocks)):
                if self.blocks[q][0] == "p":
                    first = q; break
            if first == start:
                _, runs, props = self.blocks[first]
                self.blocks[first] = ("p", lab_runs + [("\t", {})] + runs, dict(props, hang=step))
            else:
                self.blocks.insert(start, ("p", lab_runs, dict(ind=ind + step, hang=step)))

    # ---------------------------------------------------------------- images
    def image_block(self, kind, src, tag=None):
        self.images.append((kind, src, tag))
        self.blocks.append(("img", [[("render", len(self.images) - 1, None)]], dict(center=True), []))

    def figure(self, body):
        _, j = opt(body, 0)
        body = body[j:]
        cap = lab = None
        # top-level caption / label (outside subfigures)
        stripped = body
        for m in list(re.finditer(r"\\begin\{subfigure\}", body)):
            pass
        rows, subcaps, cur, cursub = [], [], [], []
        i = 0
        while i < len(body):
            if body.startswith("\\begin{tikzpicture}", i):
                name, b, i = find_env(body, i)
                self.images.append(("tikz", "\\begin{tikzpicture}" + b + "\\end{tikzpicture}", None))
                cur.append(("render", len(self.images) - 1, None))
                continue
            if body.startswith("\\begin{subfigure}", i):
                name, b, i = find_env(body, i)
                w, k = group(b, skip_ws(b, 0))
                wf = self.frac(w)
                g = re.search(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", b)
                gw = self.frac(g.group(1) or "", 1.0)
                cur.append(("file", g.group(2), wf * gw))
                sc = re.search(r"\\caption\{", b)
                if sc:
                    t, _ = group(b, sc.end() - 1); cursub.append(t)
                continue
            m = re.match(r"\\includegraphics(\[[^\]]*\])?\{([^}]*)\}", body[i:])
            if m:
                cur.append(("file", m.group(2), self.frac(m.group(1) or "", 1.0)))
                i += len(m.group(0)); continue
            if body.startswith("\\caption{", i):
                cap, i = group(body, i + len("\\caption")); continue
            if body.startswith("\\label{", i):
                lab, i = group(body, i + len("\\label")); continue
            if body.startswith("\\\\", i):
                _, i = opt(body, i + 2)
                if cur:
                    rows.append(cur); subcaps.append(cursub); cur, cursub = [], []
                continue
            i += 1
        if cur:
            rows.append(cur); subcaps.append(cursub)
        letters = iter("abcdefghij")
        for r, sc in zip(rows, subcaps):
            self.blocks.append(("img", [r], dict(center=True, keep=True), []))
            if sc:
                runs = []
                for t in sc:
                    runs += [(f"({next(letters)}) ", dict(sz=18))] + [(x, dict(f, sz=18)) for x, f in clean_runs(INL.conv(t))] + [("        ", dict(sz=18))]
                self.blocks.append(("p", clean_runs(runs), dict(center=True, keep=True, after=60)))
        num = LAB.get(lab, ("", "?"))[1] if lab else "?"
        self.caption("Figure", num, cap or "")

    def caption(self, kind, num, cap, keep=False):
        runs = [(f"{kind} {num}: ", dict(b=True, sz=19))] + [(t, dict(f, sz=f.get("sz", 19))) for t, f in clean_runs(INL.conv(cap))]
        self.blocks.append(("p", runs, dict(caption=True, keep=keep)))

    @staticmethod
    def frac(w, default=1.0):
        m = re.search(r"([0-9.]+)\s*\\(textwidth|linewidth)", w)
        if m:
            return float(m.group(1))
        if re.search(r"\\(textwidth|linewidth)", w):
            return 1.0
        return default

    # ---------------------------------------------------------------- tables
    @staticmethod
    def size_of(s):
        m = re.search(r"\\(small|footnotesize|scriptsize)\b", s)
        return {"small": 19, "footnotesize": 17, "scriptsize": 16}[m.group(1)] if m else None

    def table_env(self, body, ind):
        _, j = opt(body, 0)
        body = body[j:]
        size = self.size_of(body.split("\\begin{tabular")[0]) or 20
        cap = re.search(r"\\caption\{", body)
        lab = re.search(r"\\label\{([^}]*)\}", body)
        if cap:
            t, _ = group(body, cap.end() - 1)
            self.caption("Table", LAB.get(lab.group(1), ("", "?"))[1] if lab else "?", t, keep=True)
        i = 0
        while True:
            m = re.search(r"\\begin\{(tabularx?)\}", body[i:])
            if not m:
                break
            name, b, end = find_env(body, i + m.start())
            self.tabular(name, b, size)
            i = end

    def tabular(self, name, b, size):
        i = 0
        if name == "tabularx":
            _, i = group(b, skip_ws(b, i))
        spec, i = group(b, skip_ws(b, i))
        cols = self.colspec(spec)
        body = b[i:]
        rows, rules_before = [], []
        pending = []
        for raw in split_top(body, "\\\\"):
            o, k = opt(raw, 0)
            if o is not None and raw[:k].strip().startswith("["):
                raw = raw[k:]
            r = raw.strip()
            while True:
                m = re.match(r"\\(toprule|midrule|bottomrule|hline|cmidrule)(\([^)]*\))?(\{[^}]*\})?\s*", r)
                if not m:
                    break
                pending.append(m.group(1)); r = r[m.end():].strip()
            if not r:
                continue
            cells = []
            for c in split_top(r, "&"):
                c = c.strip()
                mm = re.match(r"\\multicolumn\{(\d+)\}", c)
                if mm:
                    span = int(mm.group(1)); k = mm.end()
                    sp, k = group(c, k)
                    content, k = group(c, k)
                    cells.append((span, self.colspec(sp)[0][0] if self.colspec(sp) else "l", content))
                else:
                    cells.append((1, None, c))
            rows.append(cells); rules_before.append(pending); pending = []
        trailing = pending
        # render cells
        R = []
        for cells in rows:
            rr, col = [], 0
            for span, al, c in cells:
                al = al or (cols[col][0] if col < len(cols) else "l")
                runs = clean_runs(INL.conv(c, {"sz": size}))
                rr.append((span, al, runs)); col += span
            R.append(rr)
        widths = self.widths(cols, R, size, name == "tabularx")
        header_rows = 0
        for k, rb in enumerate(rules_before):
            if k > 0 and "midrule" in rb:
                header_rows = k; break
        self.blocks.append(("tbl", R, widths, rules_before, trailing, header_rows))

    @staticmethod
    def colspec(spec):
        cols, i = [], 0
        while i < len(spec):
            c = spec[i]
            if c in "@><!":
                _, i = group(spec, i + 1); continue
            if c in "lcr":
                cols.append((c, None)); i += 1
            elif c == "X":
                cols.append(("l", "X")); i += 1
            elif c in "pmb":
                w, i = group(spec, i + 1)
                m = re.match(r"([0-9.]+)\s*(cm|mm|pt|em|in)", w)
                cm = float(m.group(1)) * {"cm": 1, "mm": 0.1, "pt": 0.0353, "em": 0.39, "in": 2.54}[m.group(2)] if m else 3
                cols.append(("l", cm))
            else:
                i += 1
        return cols

    @staticmethod
    def widths(cols, R, size, full):
        chw = size / 2 * 10.5                     # twips per character (approx)
        nat = [0] * len(cols)
        for rr in R:
            col = 0
            for span, al, runs in rr:
                if span == 1 and col < len(cols):
                    L = max((len(x) for x in plain(runs).split("\n")), default=0)
                    nat[col] = max(nat[col], L * chw + 300)
                col += span
        w = []
        for k, (al, kind) in enumerate(cols):
            if kind is None:
                w.append(min(nat[k], 3800))
            elif kind == "X":
                w.append(None)
            else:
                w.append(kind * TW_PER_CM + 220)
        fixed = sum(x for x in w if x is not None)
        nx = sum(1 for x in w if x is None)
        if nx:
            rest = max(TEXT_W_TW - fixed, 1400 * nx)
            w = [rest / nx if x is None else x for x in w]
        tot = sum(w)
        if tot > TEXT_W_TW or (full and tot < TEXT_W_TW):
            # shrink (or stretch, for tabularx) the auto-width columns
            flex = [k for k, (al, kind) in enumerate(cols) if kind is None or kind == "X"] or list(range(len(cols)))
            other = sum(w[k] for k in range(len(w)) if k not in flex)
            target = TEXT_W_TW - other
            s = target / max(sum(w[k] for k in flex), 1)
            if tot > TEXT_W_TW or full:
                for k in flex:
                    w[k] *= s
        return [int(x) for x in w]

# ====================================================================== render images
def png_size(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])

def render_images(doc):
    os.makedirs(BUILD, exist_ok=True)
    for f in glob.glob(os.path.join(BUILD, "img-*.png")):
        os.remove(f)
    pages = []
    for kind, src, tag in doc.images:
        if kind == "tikz":
            pages.append("\\begin{preview}" + src + "\\end{preview}")
        else:
            env = ("\\begin{equation}\\tag{%s}" % tag + src + "\\end{equation}") if tag else ("\\[" + src + "\\]")
            pages.append("\\begin{preview}\\begin{minipage}{\\textwidth}" + env + "\\end{minipage}\\end{preview}")
    tex = ("\\documentclass[11pt,a4paper]{article}\n\\input{preamble}\n"
           "\\usepackage[active,tightpage]{preview}\n\\setlength\\PreviewBorder{3pt}\n"
           "\\begin{document}\n" + "\n\n".join(pages) + "\n\\end{document}\n")
    with open(os.path.join(BUILD, "imgs.tex"), "w") as f:
        f.write(tex)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-output-directory=_word", "_word/imgs.tex"],
                       cwd=HERE, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("LaTeX failed for figures, see _word/imgs.log\n" + r.stdout[-2000:])
    subprocess.run(["pdftoppm", "-r", str(DPI), "-png", os.path.join(BUILD, "imgs.pdf"), os.path.join(BUILD, "img")], check=True)
    files = sorted(glob.glob(os.path.join(BUILD, "img-*.png")), key=lambda p: int(re.findall(r"(\d+)\.png$", p)[0]))
    assert len(files) == len(doc.images), (len(files), len(doc.images))
    return files

# ====================================================================== OOXML writer
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

def rpr(f):
    p = []
    if f.get("tt"):
        p.append('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>')
    elif f.get("font"):
        fn = f["font"]
        p.append(f'<w:rFonts w:ascii="{fn}" w:hAnsi="{fn}" w:cs="{fn}" w:eastAsia="{fn}"/>')
    if f.get("b"):
        p.append("<w:b/>")
    if f.get("i"):
        p.append("<w:i/>")
    if f.get("color"):
        p.append(f'<w:color w:val="{f["color"]}"/>')
    sz = f.get("sz")
    if f.get("tt") and sz:
        sz = int(sz * 0.92)
    if sz:
        p.append(f'<w:sz w:val="{int(sz)}"/><w:szCs w:val="{int(sz)}"/>')
    if f.get("vert"):
        p.append(f'<w:vertAlign w:val="{f["vert"]}"/>')
    return "<w:rPr>" + "".join(p) + "</w:rPr>" if p else ""

def runs_xml(runs):
    out = []
    for t, f in runs:
        rp = rpr(f)
        parts = re.split(r"(\t|\n)", t)
        for part in parts:
            if part == "\t":
                out.append(f"<w:r>{rp}<w:tab/></w:r>")
            elif part == "\n":
                out.append(f"<w:r>{rp}<w:br/></w:r>")
            elif part:
                out.append(f'<w:r>{rp}<w:t xml:space="preserve">{escape(part)}</w:t></w:r>')
    return "".join(out)

def ppr(props, style=None):
    p = []
    if style:
        p.append(f'<w:pStyle w:val="{style}"/>')
    if props.get("keep"):
        p.append("<w:keepNext/>")
    sp = []
    if "before" in props:
        sp.append(f'w:before="{props["before"]}"')
    if "after" in props:
        sp.append(f'w:after="{props["after"]}"')
    if sp:
        p.append("<w:spacing " + " ".join(sp) + "/>")
    ind, hang = props.get("ind", 0), props.get("hang", 0)
    if ind or hang:
        p.append(f'<w:ind w:left="{ind}"' + (f' w:hanging="{hang}"' if hang else "") + "/>")
    if props.get("center"):
        p.append('<w:jc w:val="center"/>')
    return "<w:pPr>" + "".join(p) + "</w:pPr>"

class Writer:
    def __init__(self, files):
        self.files = files
        self.media = []                # (zip name, path)
        self.rels = []                 # (rid, type, target)
        self.pic = 0

    def image(self, path, width_emu=None):
        w, h = png_size(path)
        if width_emu is None:
            cx = int(w / DPI * 914400)
        else:
            cx = int(width_emu)
        cx = min(cx, TEXT_W_EMU)
        cy = int(cx * h / w)
        self.pic += 1
        name = f"image{self.pic}.png"
        rid = f"rIdImg{self.pic}"
        self.media.append((name, path))
        self.rels.append((rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", "media/" + name))
        n = self.pic
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{n}" name="Picture {n}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
                f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')

    def body(self, doc, title, subtitle):
        X = []
        for b in doc.blocks:
            k = b[0]
            if k == "title":
                X.append(f'<w:p>{ppr({}, "Title")}{runs_xml([(title, {})])}</w:p>')
                X.append(f'<w:p>{ppr({}, "Subtitle")}{runs_xml([(subtitle, {})])}</w:p>')
                X.append(f'<w:p>{ppr(dict(center=True, after=0))}{runs_xml(INL.conv(chr(92) + "AUTHOR"))}</w:p>')
                X.append(f'<w:p>{ppr(dict(center=True, after=360))}{runs_xml([(datetime.date.today().strftime("%-d %B %Y"), {})])}</w:p>')
            elif k == "toc":
                X.append(f'<w:p>{ppr({}, "TOCHeading")}{runs_xml([("Contents", {})])}</w:p>')
                entries = "".join(
                    f'<w:p>{ppr({}, "TOC" + str(l))}{runs_xml([(num + chr(9) + t, {})])}</w:p>' for l, num, t in doc.headings)
                X.append('<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
                         '<w:r><w:instrText xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText></w:r>'
                         '<w:r><w:fldChar w:fldCharType="separate"/></w:r></w:p>' + entries +
                         '<w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
            elif k == "pb":
                X.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            elif k == "h":
                _, lvl, num, runs = b
                X.append(f'<w:p>{ppr({}, "Heading" + str(lvl))}{runs_xml([(num + chr(9), {})] + runs)}</w:p>')
            elif k == "p":
                _, runs, props = b
                style = "Caption" if props.get("caption") else None
                X.append(f'<w:p>{ppr(props, style)}{runs_xml(runs)}</w:p>')
            elif k == "img":
                _, rows, props, _ = b
                for row in rows:
                    parts = []
                    for kind, ref, wf in row:
                        if kind == "render":
                            parts.append(self.image(self.files[ref]))
                        else:
                            parts.append(self.image(os.path.join(HERE, "figures", ref), wf * TEXT_W_EMU * 0.98))
                        parts.append('<w:r><w:t xml:space="preserve"> </w:t></w:r>')
                    X.append(f'<w:p>{ppr(dict(props, before=120, after=60))}{"".join(parts[:-1])}</w:p>')
            elif k == "code":
                for line in b[1]:
                    X.append('<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr>' + runs_xml([(line, {})]) + "</w:p>")
            elif k == "tbl":
                X.append(self.table(*b[1:]))
                X.append('<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')
        return "".join(X)

    @staticmethod
    def table(R, widths, rules_before, trailing, header_rows):
        def border(rule):
            sz = 4 if rule in ("midrule", "cmidrule", "hline") else 10
            return f'w:val="single" w:sz="{sz}" w:space="0" w:color="000000"'
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        tw = sum(widths)
        out = [f'<w:tbl><w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
               '<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar></w:tblPr>'
               f'<w:tblGrid>{grid}</w:tblGrid>']
        for ri, rr in enumerate(R):
            top = rules_before[ri][-1] if rules_before[ri] else None
            bottom = (trailing[-1] if trailing else None) if ri == len(R) - 1 else None
            trpr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if ri < header_rows else "") + "</w:trPr>"
            cells, col = [], 0
            for span, al, runs in rr:
                w = sum(widths[col:col + span])
                b = ""
                if top:
                    b += f"<w:top {border(top)}/>"
                if bottom:
                    b += f"<w:bottom {border(bottom)}/>"
                jc = {"c": "center", "r": "right"}.get(al, "left")
                cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>' + (f'<w:gridSpan w:val="{span}"/>' if span > 1 else "")
                             + (f"<w:tcBorders>{b}</w:tcBorders>" if b else "") + "</w:tcPr>"
                             f'<w:p><w:pPr><w:spacing w:before="30" w:after="30" w:line="240" w:lineRule="auto"/><w:jc w:val="{jc}"/></w:pPr>'
                             f"{runs_xml(runs)}</w:p></w:tc>")
                col += span
            out.append(f"<w:tr>{trpr}{''.join(cells)}</w:tr>")
        out.append("</w:tbl>")
        return "".join(out)

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri" w:eastAsia="Calibri"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="1800" w:after="120"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:sz w:val="40"/><w:szCs w:val="40"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="480"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="28"/><w:szCs w:val="28"/><w:color w:val="404040"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:tabs><w:tab w:val="left" w:pos="567"/></w:tabs><w:spacing w:before="360" w:after="160"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/><w:szCs w:val="32"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:keepLines/><w:tabs><w:tab w:val="left" w:pos="680"/></w:tabs><w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="25"/><w:szCs w:val="25"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="60" w:after="240"/></w:pPr><w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TOCHeading"><w:name w:val="TOC Heading"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:before="240" w:after="200"/></w:pPr><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:pPr><w:tabs><w:tab w:val="left" w:pos="440"/><w:tab w:val="right" w:leader="dot" w:pos="9062"/></w:tabs><w:spacing w:before="120" w:after="40"/></w:pPr><w:rPr><w:b/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC2"><w:name w:val="toc 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:pPr><w:tabs><w:tab w:val="left" w:pos="1000"/><w:tab w:val="right" w:leader="dot" w:pos="9062"/></w:tabs><w:spacing w:after="20"/><w:ind w:left="220"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:left="200"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="16"/><w:szCs w:val="16"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/><w:pPr><w:jc w:val="center"/><w:spacing w:after="0"/></w:pPr><w:rPr><w:sz w:val="18"/></w:rPr></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>"""

def write_docx(doc, files, title, subtitle):
    W = Writer(files)
    body = W.body(doc, title, subtitle)
    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="567" w:gutter="0"/>'
            '<w:titlePg/></w:sectPr>')
    document = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document {NS}><w:body>{body}{sect}</w:body></w:document>'
    footer = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:ftr ' + NS + '><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
              '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
              '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')
    rels = [("rIdStyles", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles", "styles.xml"),
            ("rIdSettings", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings", "settings.xml"),
            ("rIdFooter", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer", "footer1.xml")] + W.rels
    rels_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(f'<Relationship Id="{a}" Type="{b}" Target="{c}"/>' for a, b, c in rels) + "</Relationships>")
    settings = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:defaultTabStop w:val="709"/><w:updateFields w:val="true"/><w:compat><w:compatSetting w:name="compatibilityMode" '
                'w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>')
    ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
              '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
              '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
              '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
              '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
              '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
              '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
              '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>')
    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                 '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + escape(title) + '</dc:title></cp:coreProperties>')
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/settings.xml", settings)
        z.writestr("word/footer1.xml", footer)
        z.writestr("word/_rels/document.xml.rels", rels_xml)
        for name, path in W.media:
            z.write(path, "word/media/" + name)
    return W.pic

# ====================================================================== main
def main():
    src = expand_inputs(strip_comments(read("main.tex")))
    t = re.search(r"\\title\{", src)
    title_src, _ = group(src, t.end() - 1)
    parts = re.split(r"\\\\(?:\[[^\]]*\])?", title_src)
    title = plain(clean_runs(INL.conv(parts[0])))
    subtitle = plain(clean_runs(INL.conv(parts[1]))) if len(parts) > 1 else ""
    body = src[src.index("\\begin{document}") + len("\\begin{document}"):src.index("\\end{document}")]
    doc = Doc()
    doc.parse(body)
    files = render_images(doc)
    npic = write_docx(doc, files, title, subtitle)
    print(f"{OUT}: {len(doc.blocks)} blocks, {len(doc.headings)} headings, {npic} pictures "
          f"({len(doc.images)} rendered by LaTeX)")

if __name__ == "__main__":
    main()
