# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

import inspect
import os
import shutil
import sys
from pathlib import Path

source_dir = Path(__file__).resolve().parent
repo_root = source_dir.parents[1]

# Prefer this checkout even if the environment contains another DISDRODB installation.
sys.path.insert(0, str(repo_root))
import disdrodb  # noqa: E402

# -- Project information -----------------------------------------------------

project = "disdrodb"
copyright = "LTE - Environmental Remote Sensing Lab - EPFL"
author = "LTE - Environmental Remote Sensing Lab - EPFL"


# Copy the tutorial from the same checkout as the API documentation.
notebook = Path("tutorials/reader_preparation.ipynb")
shutil.copyfile(repo_root / notebook, source_dir / notebook)


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.coverage",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.coverage",
    "sphinx.ext.linkcode",
    # "sphinx_design",
    # "sphinx_gallery.gen_gallery",
    # "sphinx.ext.autosectionlabel",
    "sphinx_mdinclude",
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    # "myst_parser",
    "nbsphinx",
]

# Set up mapping for other projects' docs
intersphinx_mapping = {
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "python": ("https://docs.python.org/3/", None),
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "dask": ("https://docs.dask.org/en/stable/", None),
    "pydantic": ("https://docs.pydantic.dev/latest/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/reference/", None),
}
always_document_param_types = True

# Warn when a reference is not found in docstrings
nitpicky = True
nitpick_ignore = [
    ("py:class", "optional"),
    ("py:class", "any"),
    ("py:class", "array-like"),
    ("py:class", "datetime-like"),
    ("py:class", "sequence"),
    ("py:class", "file-like object"),
    ("py:class", "ConfigDict"),
    ("py:class", "Path-like"),
    ("py:class", "pytmatrix.Scatterer"),
    # Autodoc lists this external base class for NoDatesSafeLoader.
    ("py:class", "yaml.loader.SafeLoader"),
    # For traitlets docstrings
    ("py:class", "All"),
    ("py:class", "t.Any"),
    ("py:class", "t.Iterable"),
    ("py:class", "sorted"),
    ("py:class", "dictionary"),
]
nitpick_ignore_regex = [
    ("py:class", r".*[cC]allable"),
]

# The suffix of source filenames.
source_suffix = [".rst", ".md"]

# For a class, combine class and __init__ docstrings
autoclass_content = "both"

# Napoleon settings
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False

# The name of the Pygments (syntax highlighting) style to use.
pygments_style = "sphinx"


# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_book_theme"
html_title = "disdrodb"
html_theme_options = {
    "repository_url": "https://github.com/ltelab/disdrodb",
    "repository_branch": "main",
    "use_repository_button": True,
    "use_edit_page_button": True,
    # "use_source_button": True,
    "use_issues_button": True,
    # "use_repository_button": True,
    "use_download_button": True,
    # "use_sidenotes": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["static"]
html_css_files = ["code-labels.css"]


# -- Automatically run apidoc to generate rst from code ----------------------
# https://github.com/readthedocs/readthedocs.org/issues/1139
def run_apidoc(_):
    """Generate the API pages from the local package."""
    from sphinx.ext.apidoc import main

    module_dir = repo_root / "disdrodb"
    main(["-f", "-o", str(source_dir / "api"), str(module_dir), str(module_dir / "tests")])


def setup(app):
    """Generate API pages before Sphinx reads the source files."""
    app.connect("builder-inited", run_apidoc)


# Function to resolve source code links for `linkcode`
# adapted from NumPy, Pandas implementations
def linkcode_resolve(domain, info):
    """Return the GitHub source URL for a Python object."""
    if domain != "py":
        return None

    modname = info["module"]
    fullname = info["fullname"]

    submod = sys.modules.get(modname)
    if submod is None:
        return None

    obj = submod
    for part in fullname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    try:
        fn = inspect.getsourcefile(inspect.unwrap(obj))
    except TypeError:
        try:  # property
            fn = inspect.getsourcefile(inspect.unwrap(obj.fget))
        except (AttributeError, TypeError):
            fn = None
    if not fn:
        return None

    try:
        source, lineno = inspect.getsourcelines(obj)
    except TypeError:
        try:  # property
            source, lineno = inspect.getsourcelines(obj.fget)
        except (AttributeError, TypeError):
            lineno = None
    except OSError:
        lineno = None

    linespec = f"#L{lineno}-L{lineno + len(source) - 1}" if lineno else ""
    fn = os.path.relpath(fn, start=os.path.dirname(disdrodb.__file__))
    ref = "main" if "+" in disdrodb.__version__ else f"v{disdrodb.__version__}"
    return f"https://github.com/ltelab/disdrodb/blob/{ref}/disdrodb/{fn}{linespec}"
