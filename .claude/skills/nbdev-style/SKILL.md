---
name: nbdev-style
description: 'Author a Jupyter notebook that IS a library module, in the fastcore/nbdev style — #| default_exp + #| export cells, crisp one-line backtick docstrings, a simple inline example first then wrapped into a function/class, tests (test_eq/test_fail/test_close) right after each definition, complex classes built incrementally with @patch/@patch_to, and a "# Export -" + nbdev_export() finale. Use when the user mentions nbdev, "nbdev-style", #| export, exporting a notebook to a module, building a library in notebooks, or asks to write an nbdev source notebook on a topic.'
---

# nbdev-style

Write a notebook that compiles to a `.py` module. The notebook is the source of truth: code, docs, and tests live together, in order, and read top-to-bottom like prose. This is the fastcore house style.

**Related:** `pragmatic-py` is the deeper catalogue of the code idioms (`store_attr`, `L`, `@delegates`, `Self`, etc.) — lean on it for *how to write the code*; this skill is *how to lay out the notebook*.

## The skeleton

Every nbdev notebook opens and closes the same way:

```
[1] code: #| default_exp <module_name>          # once, first cell
[2] code: #| export                             # public imports (exported to the .py)
         from fastcore.imports import *
         ...
[3] code: #| hide                               # test-only imports, NOT exported
         from fastcore.test import *
         from nbdev.showdoc import *
[4] md  : # Title
         > One-line subtitle
... body ...
[N-1] md: # Export -
[N] code: #| hide
         import nbdev; nbdev.nbdev_export()
```

`scripts/scaffold.py` emits this skeleton as a valid `.ipynb` — run it with `uv run python scripts/scaffold.py <module> "<Title>" -o nbs/NN_<module>.ipynb` to start a new notebook, then fill the body.

## Directives

| Directive | Use |
|---|---|
| `#\| default_exp mod` | First cell only. Sets the target module. |
| `#\| export` | Code that goes into the `.py`. |
| `#\| exports` | Export **and** show the source in rendered docs (e.g. a key constant/instance like `S = Style()`). |
| `#\| hide` | Keep in the notebook but exclude from docs (test setup, internal `_helpers`, the export finale). |
| `#\| eval: false` | Don't run this cell during `nbdev_test` (network calls, slow work). |

## The authoring rhythm

This is the core of the style. For each concept, loop:

1. **Show it raw first.** A plain inline example proving the idea — no function yet.
2. **Wrap it into an exported definition.** `#| export` + a crisp one-line backtick docstring.
3. **Narrate in markdown.** 1–3 sentences, second person, backticks around code names. Say *why*, or what the next example demonstrates.
4. **Test immediately, in the very next cell.** `test_eq`/`test_fail`/`test_close`. Tests double as documentation — they show the intended API. Add a markdown line + another test for each variation or edge case.

```python
# raw first — prove the pattern inline
print(str(StyleCode('blue', 34, 'fg')) + 'hello')
```
```python
#| export
def ifnone(a, b):
    "`b` if `a` is None else `a`"
    return b if a is None else a
```
> Since `b if a is None else a` is such a common pattern, we wrap it in a function.
```python
test_eq(ifnone(None,1), 1)
test_eq(ifnone(2,   1), 2)
```

## Building a class incrementally with @patch

Don't define a 200-line class in one cell. Define a minimal skeleton, then add one method per cell with `@patch`, each followed by narration + a test. The reader learns the class one capability at a time.

```python
#| export
class L(GetAttr, CollBase):
    "Behaves like a list but can also index with a list of indices or masks"
    def __init__(self, items=None): self.items = listify(items)
```
```python
#| export
@patch
def unique(self:L, sort=False):           # self:ClassName tells @patch where it goes
    "Unique items, in stable order"
    return L(uniqueify(self, sort=sort))
```
```python
test_eq(L(4,1,2,3,4,4).unique(), [4,1,2,3])
```

Variants: `@patch_to(L)` (class as arg instead of annotation), `@patch(cls_method=True)`, `@patch(as_prop=True)`.

## Docstrings & comments

- **Docstrings:** always one line, in `"..."`, backticks around symbols, *what* not *how*. No `Args:`/`Returns:` sections.
- **Comments:** terse, explain *why* or flag a gotcha — `# required for class methods`, `# strings not flattened`. Never restate the code.
- **Param docs:** put them as docments-style trailing comments on the signature, not in the docstring:
  ```python
  def add(a:int,   # the 1st number
          b=0,     # the 2nd number
         )->int:   # their sum
      "Add `a` to `b`"
  ```
- Use `show_doc(fn)` to render a definition's signature + docstring inline where helpful.

## Test vocabulary

`test_eq`, `test_ne`, `test_eq_type`, `test_close`, `test_is`, `test_fail(f, contains='...')`, `test_warns`, `test_stdout`, and `with ExceptionExpected():`. Reach for `test_fail` to document error cases right beside the happy path.

## Checklist

- [ ] First cell `#| default_exp`; public imports under `#| export`; test imports under `#| hide`.
- [ ] `# Title` + `> subtitle` markdown header.
- [ ] Every concept: raw example → `#| export` definition → markdown → tests, in that order.
- [ ] One-line backtick docstring on every exported def/class.
- [ ] Complex classes built via `@patch`, one method + test per cell.
- [ ] `test_fail` covers the obvious error cases.
- [ ] Ends with `# Export -` then `#| hide` + `nbdev.nbdev_export()`.

See [EXAMPLE.md](EXAMPLE.md) for a complete annotated notebook in this style.
