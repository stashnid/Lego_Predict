"""Render an executed .ipynb to HTML that looks like a classic Jupyter export (math via matplotlib mathtext)."""
import base64, html, io, json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mistune
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter

nb = json.load(open(sys.argv[1]))
out = sys.argv[2]


def tex_to_svg(tex, display):
    tex = tex.strip()
    tex = tex.replace(r"\dfrac", r"\frac")
    tex = re.sub(r"\\text\{([^}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", tex)
    tex = tex.replace(r"\le ", r"\leq ").replace(r"\left(", "(").replace(r"\right)", ")")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, "$" + " ".join(tex.split()) + "$", fontsize=13 if display else 10)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.02 if display else 0.004, transparent=True)
    plt.close(fig)
    svg = buf.getvalue().decode()
    svg = svg[svg.index("<svg"):].strip()
    cls = "mathd" if display else "mathi"
    return f'<span class="{cls}">{svg}</span>'


md = mistune.create_markdown(plugins=["table"], escape=False)


def render_md(src):
    store = []

    def keep(m, display):
        store.append(tex_to_svg(m.group(1), display))
        return f"@@MATH{len(store) - 1}@@"
    src = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(m, True), src, flags=re.S)
    src = re.sub(r"\$(.+?)\$", lambda m: keep(m, False), src)
    h = md(src)
    h = re.sub(r"(https?://[^\s<)]+)", r'<a href="\1">\1</a>', h)
    # keep inline math together with neighbouring brackets/punctuation, so a line never starts with ","
    h = re.sub(r"(\(?)(@@MATH\d+@@)([,.;:)]*)", lambda m: f'<span class="nw">{m.group(1)}{m.group(2)}{m.group(3)}</span>'
               if (m.group(1) or m.group(3)) else m.group(2), h)
    for i, s in enumerate(store):
        h = h.replace(f"@@MATH{i}@@", s)
    h = re.sub(r"<p>\s*(<span class=\"mathd\">.*?</span>)\s*</p>", r'<div class="mathblock">\1</div>', h, flags=re.S)
    return h


fmt = HtmlFormatter(nowrap=True)
parts = []
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown":
        brk = ' style="page-break-before: always"' if src.lstrip().startswith("## References") else ""
        parts.append(f'<div class="md"{brk}>{render_md(src)}</div>')
        continue
    n = c["execution_count"]
    code = highlight(src, PythonLexer(), fmt)
    hide = "hide-input" in c.get("metadata", {}).get("tags", [])
    block = ['<div class="cell">'] if hide else [f'<div class="cell"><div class="row"><div class="prompt in">In&nbsp;[{n}]:</div><div class="code"><pre>{code}</pre></div></div>']
    for o in c["outputs"]:
        lab = f'Out[{n}]:' if o["output_type"] == "execute_result" else ""
        if o["output_type"] == "stream":
            body = f'<pre class="stream">{html.escape("".join(o["text"]))}</pre>'
        elif "image/png" in o["data"]:
            png = o["data"]["image/png"]
            w = int.from_bytes(base64.b64decode(png)[16:20], "big")   # PNG width from IHDR
            body = f'<img style="width:{round(w * 0.283)}px" src="data:image/png;base64,{png}">'
        elif "text/html" in o["data"]:
            body = f'<div class="df">{"".join(o["data"]["text/html"])}</div>'
        else:
            body = f'<pre class="stream">{html.escape("".join(o["data"]["text/plain"]))}</pre>'
        block.append(f'<div class="row"><div class="prompt out">{lab}</div><div class="output">{body}</div></div>')
    block.append("</div>")
    parts.append("".join(block))

css = HtmlFormatter(style="default").get_style_defs(".code")
page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>The LEGO Investment Paradox</title><style>
@page {{ size: A4; margin: 14mm 12mm; }}
body {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 13px; line-height: 1.45; color: #000; max-width: 1000px; margin: 0 auto; }}
.md {{ margin: 4px 0; }}
.md p {{ margin: 7px 0; }}
.md ul {{ margin: 6px 0; }}
.md h1 {{ font-size: 26px; margin: 10px 0 14px; }}
.md h2 {{ font-size: 21px; margin: 20px 0 8px; break-after: avoid; page-break-after: avoid; }}
.md h3 {{ font-size: 16px; margin: 14px 0 6px; break-after: avoid; page-break-after: avoid; }}
.md blockquote {{ margin: 8px 0; padding: 6px 12px; background: #fff7d6; border-left: 4px solid #f2a900; }}
.md blockquote p {{ margin: 4px 0; }}
.md code {{ font-family: monospace; font-size: 12px; background: #f2f2f2; padding: 0 3px; }}
.md a {{ color: #000; }}
.cell {{ margin: 8px 0; page-break-inside: auto; }}
.row {{ display: flex; align-items: flex-start; }}
.prompt {{ width: 64px; min-width: 64px; text-align: right; padding: 6px 6px 0 0; font-family: monospace; font-size: 11.5px; }}
.prompt.in {{ color: #303f9f; }}
.prompt.out {{ color: #d84315; }}
.code {{ flex: 1; border: 1px solid #cfcfcf; border-radius: 2px; background: #f7f7f7; }}
.code pre {{ margin: 0; padding: 4px 6px; font-family: "DejaVu Sans Mono", monospace; font-size: 11px; white-space: pre-wrap; word-break: break-word; }}
.output {{ flex: 1; padding: 4px 0 0 7px; min-width: 0; }}
.output img {{ max-width: 100%; page-break-inside: avoid; }}
pre.stream {{ margin: 0; font-family: "DejaVu Sans Mono", monospace; font-size: 11px; white-space: pre-wrap; }}
.df table {{ border: none; border-collapse: collapse; font-size: 10.5px; page-break-inside: avoid; }}
.df th, .df td {{ border: none; padding: 3px 6px; text-align: right; white-space: nowrap; }}
.df thead th {{ border-bottom: 1px solid #000; vertical-align: bottom; }}
.df tbody tr:nth-child(odd) {{ background: #f5f5f5; }}
.df tbody th {{ font-weight: bold; }}
.mathi svg {{ vertical-align: -0.25em; margin: 0 1px; }}
.nw {{ white-space: nowrap; }}
.mathblock {{ text-align: center; margin: 6px 0; }}
.mathblock svg {{ max-width: 90%; height: auto; }}
{css}
</style></head><body>
{''.join(parts)}
</body></html>"""
open(out, "w").write(page)
print("html written", len(page))
