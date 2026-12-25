"""Convert the subset of Markdown and TeX used by the paper to HTML, and number its references. No dependencies. Used by build_article.py."""

import html, os, re

SYMBOLS = {"sigma": "σ", "varphi": "φ", "Sigma": "Σ", "top": "⊤", "cdot": "·", "exp": "exp", "arg": "arg", "max": "max", "sum": "∑"}
GAP = {"quad": "1em", "qquad": "2em", ",": ".17em", ";": ".28em", "!": "0em"}


def mathml(tex, block=False):
    """Convert the subset of TeX used by the paper to MathML: letters, numbers, Greek, subscripts, superscripts, fractions."""
    toks = re.findall(r"\\[a-zA-Z]+|\\[,;!*]|[0-9]*\.?[0-9]+|[a-zA-Z]|\S", tex); k = 0

    def group():
        nonlocal k
        if toks[k] == "{":
            k += 1; out = row("}"); k += 1
            return "<mrow>" + out + "</mrow>"
        return atom()

    def atom():
        nonlocal k
        x = toks[k]; k += 1
        if x == "\\frac": a = group(); b = group(); return f"<mfrac>{a}{b}</mfrac>"
        if x in ("\\left", "\\right", "\\big"): x = toks[k]; k += 1; return f"<mo{' stretchy=\"true\"' if block else ''}>{html.escape(x)}</mo>"
        if x[0] == "\\" and x[1:] in GAP: return f"<mspace width='{GAP[x[1:]]}'/>"
        if x == "\\*": return "<mo>*</mo>"
        if x[0] == "\\":
            w = SYMBOLS[x[1:]]; return f"<mo>{w}</mo>" if x[1:] in ("cdot", "top", "sum") else f"<mi{' mathvariant=\"normal\"' if len(w) > 1 else ''}>{w}</mi>"
        return f"<mn>{x}</mn>" if re.match(r"[0-9.]", x) else f"<mi>{x}</mi>" if x.isalpha() else f"<mo>{'−' if x == '-' else html.escape(x)}</mo>"

    def row(end=None):
        nonlocal k
        out = []
        while k < len(toks) and toks[k] != end:
            a = atom(); sub = sup = None
            while k < len(toks) and toks[k] in "_^":
                t = toks[k]; k += 1; g = group()
                if t == "_": sub = g
                else: sup = g
            out.append(f"<msubsup>{a}{sub}{sup}</msubsup>" if sub and sup else f"<msub>{a}{sub}</msub>" if sub else f"<msup>{a}{sup}</msup>" if sup else a)
        return "".join(out)
    return f"<math display='{'block' if block else 'inline'}'><mrow>{row()}</mrow></math>"


def inline(s):
    keep = []
    def put(x): keep.append(x); return f"\0{len(keep) - 1}\0"
    s = re.sub(r"`([^`]+)`", lambda m: put(f"<code>{html.escape(m.group(1))}</code>"), s)
    s = re.sub(r"\$([^$]+)\$", lambda m: put(mathml(m.group(1))), s)
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s); s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"arXiv:(\d{4}\.\d{4,5})", r"<a href='https://arxiv.org/abs/\1'>arXiv:\1</a>", s)
    s = re.sub(r"doi:(10\.\S+)", lambda m: f"<a href='https://doi.org/{m.group(1)}'>doi:{m.group(1)}</a>", s)
    return re.sub("\0(\\d+)\0", lambda m: keep[int(m.group(1))], s)


NUMBER = re.compile(r"[−+-]?\d[\d.,:]*%?(?: (?:de|of|a|to) \d+)?(?: \((?:\d+ (?:a|to) \d+)\))?(?: pontos| points)?(?: \[[^\]]+\])?")


def table(rows, kind):
    """Return a table with ruled rows. Columns of numbers are centred, and an empty cell is shown as a dash."""
    plain = lambda c: re.sub(r"[*`]", "", c).strip(); body = [[c or "–" for c in r] for r in rows[2:]]; classes = []
    for j in range(len(rows[0])):
        filled = [plain(r[j]) for r in body if plain(r[j]) != "–"]; number = bool(filled) and sum(bool(NUMBER.fullmatch(c)) for c in filled) >= .8 * len(filled)
        classes.append("k" if number and j == 0 else "n" if number else "w" if j == 0 and sum(len(plain(r[0])) for r in body) > 18 * len(body) else "")
    def cell(tag, c, j):
        k = classes[j] + (" s" if tag == "td" and len(plain(c)) < 15 else "") + (" e" if tag == "td" and c == "–" else ""); return f"<{tag}" + (f" class='{k.strip()}'" if k.strip() else "") + f">{inline(c)}</{tag}>"
    line = lambda r: "<tr>" + "".join(cell("td", c, j) for j, c in enumerate(r)) + "</tr>"
    return f"<div class='table{kind}'><table><thead><tr>" + "".join(cell("th", c, j) for j, c in enumerate(rows[0])) + "</tr></thead><tbody>" + "".join(map(line, body)) + "</tbody></table></div>"


def to_html(md, base):
    out, ls, k = [], md.split("\n"), 0
    while k < len(ls):
        l = ls[k]
        if not l.strip(): k += 1; continue
        if m := re.match(r"(#+) (.*)", l): out.append(f"<h{len(m[1])}>{inline(m[2])}</h{len(m[1])}>"); k += 1; continue
        if m := re.match(r"!\[(.*)\]\((.*)\)$", l): out.append(f"<figure role='img' aria-label='{html.escape(re.sub('[*]', '', m[1]), quote=True)}'>{open(os.path.join(base, m[2]), encoding='utf-8').read()}<figcaption>{inline(m[1])}</figcaption></figure>"); k += 1; continue
        if l.startswith("$$"):
            t = l.strip("$ ")
            while not ls[k].rstrip().endswith("$$") or ls[k].strip() == "$$" and not t: k += 1; t += " " + ls[k].strip("$ ")
            out.append(mathml(t, True)); k += 1; continue
        if l.startswith("|"):
            rows = []
            while k < len(ls) and ls[k].startswith("|"): rows.append([c.strip() for c in ls[k].strip().strip("|").split("|")]); k += 1
            size = sum(len(c) for r in rows for c in r); whole = " whole" if len(rows) < 19 and size < 1500 or len(rows) < 6 and size < 3000 else ""      # Short tables are not split between pages.
            if len(rows[0]) > 9: whole += " wide"      # Tables with many columns are set in small type.
            if size > 250 * len(rows): whole += " long"      # Tables with tall rows may break at any row.
            out.append(table(rows, whole)); continue
        if m := re.match(r"(- |\d+\. )", l):
            tag, items, pat = ("ul", [], r"- ") if m[1] == "- " else ("ol", [], r"\d+\. ")
            while k < len(ls) and ls[k].strip():
                if re.match(pat, ls[k]): items.append(re.sub("^" + pat, "", ls[k]))
                else: items[-1] += " " + ls[k].strip()
                k += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(i)}</li>" for i in items) + f"</{tag}>"); continue
        if l.startswith("> "):
            q = []
            while k < len(ls) and ls[k].startswith(">"): q.append(ls[k].lstrip("> ")); k += 1
            out.append("<blockquote>" + "<br>".join(inline(x) for x in q) + "</blockquote>"); continue
        p = []
        while k < len(ls) and ls[k].strip() and not re.match(r"(#+ |\||\$\$|- |!\[|> )", ls[k]): p.append(ls[k].strip()); k += 1
        out.append(f"<p{' class=caption' if p[0].startswith(('**Table', '**Tabela')) else ''}>{inline(' '.join(p))}</p>")
    return dress("\n".join(out))


def dress(page):
    """Wrap the front matter and the abstract in their own blocks."""
    page = re.sub(r"(</h1>\n)(.*?)(\n<h2>)", r"\1<div class='front'>\n\2\n</div>\3", page, count=1, flags=re.S)
    return re.sub(r"(<h2>(?:Abstract|Resumo)</h2>.*?)(?=\n<h2>)", r"<section class='abstract'>\n\1\n</section>", page, count=1, flags=re.S)


STYLE = """
body{font:16.5px/1.5 'Times New Roman',Times,'Liberation Serif',serif;color:#111;background:#fff;max-width:44rem;margin:2.5rem auto;padding:0 1.25rem}
h1{font-size:1.62rem;line-height:1.28;text-align:center;margin:1.2rem 5% 1rem}h2{font-size:1.17rem;text-align:center;margin:2rem 0 .6rem}h3{font-size:1.04rem;text-align:center;margin:1.4rem 0 .45rem}
p{text-align:justify;margin:.55rem 0}p:has(code~code~code){text-align:left}li{text-align:justify;margin:.22rem 0}ul,ol{margin:.5rem 0 .7rem;padding-left:1.9rem}
.front p{text-align:center;margin:.15rem 0}.front p:first-of-type{font-size:1.08rem}
.abstract{margin:1.4rem 7% 1.6rem;font-size:.94em}.abstract h2{font-size:1.06rem;margin:.4rem 0 .35rem}
blockquote{margin:.9rem 6%;padding:.55rem .95rem;border:1px solid #999;text-align:left;line-height:1.55}
figure{margin:1.5rem 0}figure svg{max-width:100%;height:auto;display:block;margin:auto}figcaption,.caption{font-size:.9rem;line-height:1.4;text-align:left;margin:.7rem 3% .45rem}figcaption{margin-bottom:1rem}
.table{overflow-x:auto;margin:.4rem 0 1.5rem}table{border-collapse:collapse;font-size:.88rem;line-height:1.34;font-variant-numeric:tabular-nums;width:100%;border-top:1.5px solid #222;border-bottom:1.5px solid #222}
th{text-align:left;font-weight:bold;border-bottom:1px solid #222;padding:.42rem .5rem;vertical-align:middle}td{padding:.36rem .5rem;vertical-align:middle;border-bottom:.7px solid #c3c9d0}
tbody tr:last-child td{border-bottom:0}.n{text-align:center}.k{width:1%}.k,.s,td.n{white-space:nowrap}.w{min-width:8.2rem}.e{color:#777}.long td{vertical-align:top}
code{font:.84em Consolas,Menlo,monospace}math[display=block]{margin:.8rem 0}a{color:#1b4f9c;text-decoration:none}
.wide table{font-size:.72rem}.wide th,.wide td{padding:.3rem .35rem .3rem 0}.wide td:first-child{min-width:9rem}
@media print{body{font-size:10.6pt;line-height:1.36;margin:0;padding:0;max-width:none}h1{font-size:16.5pt}h2{font-size:12.4pt}h3{font-size:11pt}.abstract{font-size:10pt;line-height:1.33}table{font-size:9pt;line-height:1.3}figcaption,.caption{font-size:9.4pt;line-height:1.32}p,li{hyphens:auto;orphans:2;widows:2}
.wide table{font-size:6.8pt;table-layout:fixed}tbody tr:nth-child(-n+2){break-after:avoid}tbody tr:nth-last-child(-n+3){break-before:avoid}.long tbody tr:nth-child(n){break-before:auto;break-after:auto}.table{overflow:visible}h2,h3{break-after:avoid}figure,tr,.whole,.caption,blockquote{break-inside:avoid}.caption{break-after:avoid}a{color:inherit}@page{size:A4;margin:26mm;@bottom-center{content:counter(page);font:9.5pt 'Times New Roman',serif;color:#333}}}
"""


def renumber(text):
    """Number the references in order of citation."""
    before, rest = text.split("## References\n", 1); refs, after = rest.split("\n## ", 1); one = r"(?:\d+|@[a-z]+\d*)"; cites = rf"\[({one}(?:, {one})*)\]"; order = []
    for m in re.finditer(cites, before + after):
        for x in m[1].split(", "):
            if x not in order: order.append(x)
    entry = {m[1]: m[2] for m in re.finditer(rf"^({one})\. (.*)$", refs, re.M)}
    assert sorted(order) == sorted(entry), ("cited but not listed, or listed but not cited", sorted(set(order) ^ set(entry)))
    new = {x: k for k, x in enumerate(order, 1)}; change = lambda t: re.sub(cites, lambda m: "[" + ", ".join(map(str, sorted(new[x] for x in m[1].split(", ")))) + "]", t)
    return change(before) + "## References\n\n" + "\n".join(f"{k}. {entry[x]}" for k, x in enumerate(order, 1)) + "\n\n## " + change(after)


def typeset(text):
    """Set minus signs, and keep each interval on one line."""
    text = re.sub(r"(?<![\w.,/:)\]-])-(?=\.?\d)", "−", text)
    return re.sub(r"\[([−\d.]+), ([−\d.]+)\]", "[\\1,\u00a0\\2]", text)
