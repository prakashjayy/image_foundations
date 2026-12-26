#!/usr/bin/env python
"Emit a skeleton nbdev notebook with the standard opening + export-finale cells."
import json, argparse, sys, uuid
from pathlib import Path

def _id():         return uuid.uuid4().hex[:8]
def code(src):     return {"cell_type":"code","id":_id(),"metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def markdown(src): return {"cell_type":"markdown","id":_id(),"metadata":{},"source":src.splitlines(keepends=True)}

def skeleton(mod, title):
    return [
        code(f"#| default_exp {mod}"),
        code("#| export\nfrom fastcore.basics import *\nfrom fastcore.foundation import *"),
        code("#| hide\nfrom fastcore.test import *\nfrom nbdev.showdoc import *"),
        markdown(f"# {title}\n\n> One-line subtitle"),
        markdown("## First concept\n\nNarrate, then show a raw example, wrap it, and test it."),
        markdown("# Export -"),
        code("#| hide\nimport nbdev; nbdev.nbdev_export()"),
    ]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module", help="module name for `#| default_exp` (e.g. interval)")
    p.add_argument("title",  help="notebook title (e.g. 'Intervals')")
    p.add_argument("-o","--out", help="output .ipynb path (default: <module>.ipynb)")
    a = p.parse_args()
    nb = {"cells":skeleton(a.module, a.title),
          "metadata":{"kernelspec":{"display_name":"python3","language":"python","name":"python3"}},
          "nbformat":4, "nbformat_minor":5}
    out = Path(a.out or f"{a.module}.ipynb")
    if out.exists(): sys.exit(f"refusing to overwrite existing {out}")
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out}")

if __name__ == "__main__": main()
