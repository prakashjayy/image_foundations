# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Run:** Always use the `uv` virtual environment for running Python code. Activate with `source .venv/bin/activate` or prefix commands with `uv run`. Never use conda or system Python.
**Git:** Never add `Co-Authored-By` lines to commit messages. Never mention Claude, Anthropic, or any AI assistant in commit messages, PR descriptions, or code comments unless the user explicitly asks.

- **Python style:** all Python here follows the `pragmatic-py` skill. Load it before the first `.py` edit of each session, and check the diff against it before committing.
- **Notebooks (nbdev):** when a notebook is the source of a library module, follow the `nbdev-style` skill (raw example → `#| export` def → markdown → tests, one concept at a time; build classes incrementally with `@patch`). Never edit the generated `.py` by hand; edit the notebook and re-export with `nbdev_export()`. The course notebooks in `notebooks/` are lessons, not library source, and are not exported.
- **Markdown prose:** write each paragraph as one unbroken line — no hard-wrapping or manual line breaks in the middle of a paragraph; let it soft-wrap in the editor. Keep tables, code fences, headings, and list items on their own lines as usual (one list item per line, not wrapped).

## Conventions

Bias toward caution over speed; for trivial tasks, use judgment.

@.claude/conventions/think-before-coding.md
@.claude/conventions/simplicity.md
@.claude/conventions/surgical-changes.md
@.claude/conventions/goal-driven-execution.md
