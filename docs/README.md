# DISDRODB documentation

DISDRODB's documentation is built using the powerful [Sphinx](https://www.sphinx-doc.org/en/master/) framework,
styled with [Book Theme](https://sphinx-book-theme.readthedocs.io/en/stable/index.html).

All documentation source files are neatly organized in the `docs/` directory within the project's repository.

______________________________________________________________________

### Build the documentation

To build the documentation locally, follow these three steps.

**1. Set up the Python environment for building the documentation**

The packages required to build the documentation are listed in the [environment.yaml](environment.yaml) file.

We recommend creating a dedicated environment for the documentation.
From the root of your local DISDRODB repository, navigate to the `docs/` directory and create the environment.

```bash
cd docs
conda env create -f environment.yaml
```

This creates the `build-doc-disdrodb` environment and installs the documentation tools.
If the environment already exists, use `conda env update -f environment.yaml` instead.

If you use micromamba, create the environment with `micromamba create -f environment.yaml`
and activate it in step 2 with `micromamba activate build-doc-disdrodb`.

**2. Activate the environment and install your local version of DISDRODB**

Stay in the `docs/` directory and run the following commands.

```bash
conda activate build-doc-disdrodb
python -m pip install -e ..
```

The `..` points to the repository root, one directory above `docs/`.
The `-e` option installs DISDRODB in editable mode.
This lets you change the Python code and docstrings and preview your changes without reinstalling the package.

**3. Generate the documentation**

From the `docs/` directory, run the following command.

```bash
make clean html
```

This removes the previous build and generates the HTML pages.
Open `build/html/index.html` in your browser to view the documentation.
Check the terminal output for warnings or errors.

______________________________________________________________________

### Preview your changes

Edit the documentation pages in `docs/source/` or the Python docstrings in `disdrodb/`.
For the reader tutorial, edit `tutorials/reader_preparation.ipynb` in the repository root.
Sphinx copies the notebook into the documentation during the build.

With the environment active, run `make html` from the `docs/` directory and refresh your browser.
You can repeat this step each time you make changes.

### How Read the Docs builds the documentation

[Read the Docs](https://disdrodb.readthedocs.io/en/latest/) uses the same environment file.
The [build configuration](../.readthedocs.yaml) tells it to install DISDRODB from the Git commit being documented.
The `latest` documentation follows the `main` branch of [ltelab/disdrodb](https://github.com/ltelab/disdrodb).
Your local edits are visible only on your computer until you publish them.
