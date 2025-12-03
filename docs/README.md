# Documentation

This directory contains the Sphinx-based API documentation for the Cat Viewer project.

## Building the Documentation

### Prerequisites

Install Sphinx and the Read the Docs theme:

```bash
pip install sphinx sphinx-rtd-theme sphinx-autodoc-typehints
```

### Build HTML Documentation

From the `docs/` directory:

```bash
cd docs
make html
```

The HTML documentation will be generated in `docs/_build/html/`. Open `index.html` in a web browser to view.

### Build Other Formats

```bash
make latexpdf    # PDF documentation
make epub        # EPUB format
make man         # Manual pages
```

## Documentation Structure

- `index.rst` - Main documentation index
- `architecture.rst` - System architecture and design overview
- `api/` - API reference documentation for all modules
- `conf.py` - Sphinx configuration

## Viewing Documentation

After building, open `_build/html/index.html` in a web browser, or use a simple HTTP server:

```bash
cd _build/html
python3 -m http.server 8000
```

Then visit http://localhost:8000 in your browser.

