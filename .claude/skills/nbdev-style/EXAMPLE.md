# EXAMPLE — a complete nbdev notebook

A worked notebook for a tiny `interval` module, rendered cell-by-cell. `md` = markdown cell, `code` = code cell. Copy the *rhythm*, not the content: raw example → exported definition → narration → tests; class skeleton → `@patch` one method at a time.

---

`code`
```python
#| default_exp interval
```

`code`
```python
#| export
from fastcore.basics import *
from fastcore.foundation import *
```

`code`
```python
#| hide
from fastcore.test import *
from nbdev.showdoc import *
```

`md`
```markdown
# Intervals

> A small closed-interval type with overlap and merge helpers.
```

`md`
```markdown
## Clamping

We'll need to keep a number inside a range a lot, so start with the raw idea before naming it.
```

`code`  ← raw first, no function yet
```python
lo, hi, x = 0, 10, 17
max(lo, min(x, hi))
```

`code`  ← then wrap it
```python
#| export
def clamp(x, lo, hi):
    "Clip `x` into the closed range `[lo, hi]`"
    return max(lo, min(x, hi))
```

`md`
```markdown
`clamp` leaves values inside the range untouched and pulls outside values to the nearest bound.
```

`code`  ← test right after, happy path + edges + error case
```python
test_eq(clamp(17, 0, 10), 10)
test_eq(clamp(-3, 0, 10), 0)
test_eq(clamp(5,  0, 10), 5)
```

`md`
```markdown
## The `Interval` type

A closed interval is just a `lo` and a `hi`. Define the skeleton, then add behaviour one method at a time with `@patch`.
```

`code`  ← minimal skeleton class
```python
#| export
class Interval:
    "A closed interval `[lo, hi]`"
    def __init__(self, lo, hi):
        if lo > hi: raise ValueError(f"lo ({lo}) > hi ({hi})")
        store_attr()
    def __repr__(self): return f'[{self.lo}, {self.hi}]'
```

`code`
```python
Interval(0, 10)
```

`code`  ← document the error case beside the constructor
```python
test_fail(lambda: Interval(10, 0), contains='lo')
```

`md`
```markdown
`len` gives the width of the interval:
```

`code`  ← first patched method
```python
#| export
@patch
def __len__(self:Interval): return self.hi - self.lo
```

`code`
```python
test_eq(len(Interval(0, 10)), 10)
```

`md`
```markdown
`x in iv` tests membership, reusing `clamp` — a value is inside exactly when clamping leaves it unchanged:
```

`code`  ← second patched method, reusing earlier work
```python
#| export
@patch
def __contains__(self:Interval, x): return clamp(x, self.lo, self.hi) == x
```

`code`
```python
iv = Interval(0, 10)
test_eq(5 in iv,  True)
test_eq(17 in iv, False)
```

`md`
```markdown
Two intervals `overlaps` when neither lies entirely to one side of the other:
```

`code`  ← third patched method
```python
#| export
@patch
def overlaps(self:Interval, other:Interval):
    "Whether `self` and `other` share any points"
    return self.lo <= other.hi and other.lo <= self.hi
```

`code`
```python
test_eq(Interval(0,10).overlaps(Interval(5,15)),  True)
test_eq(Interval(0,10).overlaps(Interval(20,30)), False)
test_eq(Interval(0,10).overlaps(Interval(10,20)), True)   # touching counts
```

`md`
```markdown
## Merging a list of intervals

With `overlaps` in hand, merging a collection is a sort-then-sweep. Show the algorithm on a concrete list first:
```

`code`  ← raw algorithm inline before functionizing
```python
ivs = L(Interval(1,3), Interval(2,6), Interval(8,10)).sorted(key='lo')
out = [ivs[0]]
for iv in ivs[1:]:
    if iv.lo <= out[-1].hi: out[-1] = Interval(out[-1].lo, max(out[-1].hi, iv.hi))
    else: out.append(iv)
out
```

`code`  ← then capture it
```python
#| export
def merge(ivs):
    "Merge overlapping `Interval`s into a minimal sorted `L`"
    ivs = L(ivs).sorted(key='lo')
    if not ivs: return L()
    out = [ivs[0]]
    for iv in ivs[1:]:
        if iv.lo <= out[-1].hi: out[-1] = Interval(out[-1].lo, max(out[-1].hi, iv.hi))
        else: out.append(iv)
    return L(out)
```

`code`
```python
test_eq(merge([Interval(1,3), Interval(2,6), Interval(8,10)]), [Interval(1,6), Interval(8,10)])
test_eq(merge([]), [])
test_eq(merge([Interval(0,1)]), [Interval(0,1)])
```

`md`
```markdown
# Export -
```

`code`
```python
#| hide
import nbdev; nbdev.nbdev_export()
```

---

## What to notice

- **Imports split:** library imports under `#| export`, test/doc imports under `#| hide`.
- **Raw → wrapped:** `clamp` and `merge` were both shown working inline *before* being defined.
- **Class grows by `@patch`:** `Interval` started as a 4-line skeleton; `__len__`, `__contains__`, `overlaps` were each added in their own cell with a one-line narration and a test.
- **Reuse downstream:** `__contains__` calls `clamp`; `merge` uses `overlaps`'s logic — never re-implemented.
- **Tests are the docs:** every definition is followed by `test_eq`, and error cases use `test_fail(..., contains=...)`.
- **One-line backtick docstrings** on every exported def/class; comments only flag intent (`# touching counts`).
