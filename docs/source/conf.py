"""Sphinx settings shared by the development and archived HTML builds."""

import os
from pathlib import Path
import sys

source = Path(__file__).resolve().parent
sys.path.insert(0, str(source.parents[1]))
sys.path.insert(0, str(source))

from versions import ARCHIVES, build_archives  # noqa: E402
from waveletml import __version__  # noqa: E402

project = "WaveletML"
author = "Thieu"
copyright = "2025, Thieu"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
templates_path = ["_templates"]
html_theme = "sphinx_rtd_theme"
html_title = f"{project} {release}"
highlight_language = "text"
napoleon_custom_sections = ["Methods"]
autodoc_default_options = {"exclude-members": "set_score_request,set_fit_request"}
autodoc_member_order = "bysource"
archive = os.environ.get("WAVELETML_DOC_ARCHIVE")
root = "../../" if archive else ""
html_context = {
    "version_links": [("Latest", root + "index.html")]
    + [(version, root + f"versions/{version}/index.html") for version in ARCHIVES]
}


def setup(app):
    if not archive:
        app.connect("build-finished", build_archives)
