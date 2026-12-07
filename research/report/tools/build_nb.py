"""Execute cells.py cell by cell and write a Jupyter notebook (.ipynb, nbformat 4) with outputs."""
import ast, base64, contextlib, io, json, re, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src_path, out_path = sys.argv[1], sys.argv[2]
text = open(src_path, encoding="utf-8").read()
chunks = re.split(r"^# %%(.*)$", text, flags=re.M)

cells = []
for i in range(1, len(chunks), 2):
    kind = "markdown" if "[markdown]" in chunks[i] else "code"
    tm = re.search(r"tags=\[(.*?)\]", chunks[i])
    tags = [t.strip().strip('"\'') for t in tm.group(1).split(",")] if tm else []
    body = chunks[i + 1].strip("\n")
    if kind == "markdown":
        body = "\n".join(re.sub(r"^# ?", "", ln) for ln in body.splitlines())
    cells.append((kind, body.strip(), tags))

ns = {"__name__": "__main__"}
nb_cells, count = [], 0


def lines(s):
    parts = s.splitlines(keepends=True)
    return parts


for kind, body, tags in cells:
    if kind == "markdown":
        nb_cells.append({"cell_type": "markdown", "metadata": {"tags": tags} if tags else {}, "source": lines(body)})
        continue
    count += 1
    outputs = []
    buf = io.StringIO()

    def flush():
        if buf.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": lines(buf.getvalue())})
            buf.seek(0)
            buf.truncate()

    def fake_show(*a, **k):
        flush()
        for num in plt.get_fignums():
            fig = plt.figure(num)
            png = io.BytesIO()
            fig.savefig(png, format="png", bbox_inches="tight")
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.close(fig)

    def rich(obj):
        data = {"text/plain": lines(repr(obj))}
        if hasattr(obj, "to_html"):
            data["text/html"] = lines(obj.to_html())
        return data

    def fake_display(obj):
        flush()
        outputs.append({"output_type": "display_data", "metadata": {}, "data": rich(obj)})

    plt.show = fake_show
    ns["display"] = fake_display
    tree = ast.parse(body)
    last_val = None
    with contextlib.redirect_stdout(buf):
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            exec(compile(ast.Module(tree.body[:-1], []), "<cell>", "exec"), ns)
            last_val = eval(compile(ast.Expression(tree.body[-1].value), "<cell>", "eval"), ns)
        else:
            exec(compile(tree, "<cell>", "exec"), ns)
    flush()
    if last_val is not None:
        outputs.append({"output_type": "execute_result", "execution_count": count, "metadata": {}, "data": rich(last_val)})
    nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {"tags": tags} if tags else {},
                     "outputs": outputs, "source": lines(body)})

nb = {"cells": nb_cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}}
json.dump(nb, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", out_path, "cells:", len(nb_cells))
