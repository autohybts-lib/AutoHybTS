"""Generate the offline reference from the installed rc7 public API."""
from html import escape
from pathlib import Path
from inspect import getdoc, signature, isclass
import autohybts

if autohybts.__version__ != "1.0.0rc7":
    raise ValueError("Install autohybts==1.0.0rc7 before building the help file.")
out = Path(__file__).resolve().parent / "API.html"
names = [n for n in autohybts.__all__ if not n.startswith("_")]
html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AutoHybTS 1.0.0rc7 | Python API</title>
<style>body{max-width:56rem;margin:3rem auto;padding:0 1.5rem;color:#153248;
font:17px/1.55 system-ui,sans-serif}pre,code{white-space:pre-wrap;overflow-wrap:anywhere;
font:15px/1.55 monospace}code{display:block;background:#edf5f5;padding:1rem}
h2{border-top:2px solid #33756e;padding-top:1em}a{color:#09625d}
h3{margin-top:2rem}nav{display:flex;flex-wrap:wrap;gap:1em}</style>
<h1 id="top">AutoHybTS 1.0.0rc7</h1>
<p>Python API reference generated from the public classes, functions and method
docstrings. See Section 5 of the article for executable examples.</p><nav>''']
html.extend(f'<a href="#{name}">{name}</a>' for name in names)
html.append('</nav>')
def entry(name, obj, level):
    sig = str(signature(obj)) if callable(obj) else ""
    html.append(f'<h{level} id="{name}">{name}</h{level}>')
    html.append('<code>' + escape(name + sig) + '</code>')
    html.append('<pre>' + escape(getdoc(obj) or "") + '</pre>')
for name in names:
    obj = getattr(autohybts, name)
    entry(name, obj, 2)
    if isclass(obj):
        for key in sorted(vars(obj)):
            if key.startswith("_"):
                continue
            value = getattr(obj, key)
            if (callable(value) or isinstance(value, property)) and getdoc(value):
                entry(name + "." + key, value, 3)
    html.append('<a href="#top">Contents</a>')
out.write_text("\n".join(html) + "</html>\n", encoding="utf-8")
