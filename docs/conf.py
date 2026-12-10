# Sphinx configuration. Build locally with: sphinx-build -M html docs docs/_build -W
from datetime import datetime
from importlib.metadata import metadata

info = metadata("agate-sc")
project = "AGATE"
author = info["Author"]
copyright = f"{datetime.now():%Y}, {author}."
version = release = info["Version"]

extensions = [
    "myst_nb",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
]
templates_path = ["_templates"]
autosummary_generate = True
default_role = "literal"
napoleon_google_docstring = False
napoleon_numpy_docstring = True
myst_heading_anchors = 3
myst_enable_extensions = ["colon_fence"]
nb_execution_mode = "off"  # the tutorials are stored executed; their data are not part of the docs build
source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
suppress_warnings = ["myst.header"]

html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_title = project
html_theme_options = {"repository_url": "https://github.com/tamelenak/agate", "use_repository_button": True}
