"""Static checks for the LaTeX project: every custom macro and citation must resolve."""
import re
from pathlib import Path

L = Path(__file__).resolve().parents[1] / "latex"
t = (L / "main.tex").read_text(encoding="utf-8")
defs = set(re.findall(r"\\newcommand\{\\(\w+)\}", (L / "results_macros.tex").read_text(encoding="utf-8")))
defs |= set(re.findall(r"\\newcommand\{\\(\w+)\}", t))
known = {"IEEEPARstart", "IEEEkeywords", "IEEEtran", "Y"}
used = set(re.findall(r"\\([A-Z][A-Za-z]+)", t))
print("undefined custom macros:", sorted(used - defs - known))
b = (L / "refs.bib").read_text(encoding="utf-8")
keys = set(re.findall(r"@\w+\{(\w+),", b))
cites = {k.strip() for c in re.findall(r"\\cite\{([^}]*)\}", t) for k in c.split(",")}
print("missing citations:", sorted(cites - keys))
print("bib entries never cited:", sorted(keys - cites))
for fig in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", t):
    print("figure", fig, "OK" if (L / fig).exists() else "MISSING")
print("braces balanced:", t.count("{") == t.count("}"), t.count("{"), t.count("}"))
for env in ("table", "table*", "figure", "tabularx", "tabular", "tikzpicture", "equation", "enumerate", "multline"):
    print(env, t.count("\\begin{" + env + "}"), t.count("\\end{" + env + "}"))
