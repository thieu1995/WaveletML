"""Build the released guides and autodoc pages from their own Git snapshots."""

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

# Pin the commits behind the release tags before importing their Python code.
ARCHIVES = {
    "0.2.0": "f077193d5865c4735764257e680b4a3b52634fd9",
    "0.1.0": "de44ff5615aedfd43599e913b9cca2bd1288aa5d",
}


def build_archives(app, exception):
    if exception or app.builder.name != "html":
        return
    source = Path(app.srcdir)
    for version, revision in ARCHIVES.items():
        with tempfile.TemporaryDirectory() as work:
            snapshot = subprocess.check_output(
                ["git", "archive", "--format=zip", revision, "waveletml", "docs/source"],
                cwd=source.parents[1],
            )
            with zipfile.ZipFile(io.BytesIO(snapshot)) as files:
                files.extractall(work)
            target = Path(work) / "docs/source"
            for name in ("conf.py", "versions.py"):
                shutil.copy(source / name, target / name)
            shutil.copytree(source / "_templates", target / "_templates")
            # Repair historical navigation without replacing the released API or examples.
            for page in target.rglob("*.rst"):
                text = page.read_text(encoding="utf-8")
                text = text.replace(
                    "https://pypi.python.org/pypi/waveletml /", "https://pypi.org/project/waveletml/"
                )
                text = text.replace("publish-package.yaml", "publish-package.yml")
                text = text.replace("MetaPerceptron as", "WaveletML as")
                text = text.replace("28802435", "29095376").replace("28802531", "29095376")
                text = text.replace("WaveletML/tree/main/", f"WaveletML/tree/v{version}/")
                text = text.replace("WaveletML/blob/main/", f"WaveletML/blob/v{version}/")
                page.write_text(text, encoding="utf-8")
            # Older docstrings mixed Google and NumPy headings. Avoid invoking
            # every MEALPY constructor just to list the supported names.
            models = Path(work) / "waveletml/models"
            for filename in ("gd_wnn.py", "mha_wnn.py"):
                module = models / filename
                text = module.read_text(encoding="utf-8").replace(
                    "Parameters:\n    ----------", "Parameters\n    ----------"
                )
                text = text.replace("classes_ (np.ndarray", "``classes_`` (np.ndarray")
                text = text.replace(
                    "termination=None, save_population=False, **kwargs)\n",
                    "termination=None, save_population=False, ``**kwargs``)\n",
                )
                text = text.replace("get_all_optimizers().keys()", "get_all_optimizers(verbose=False).keys()")
                module.write_text(text, encoding="utf-8")
            output = Path(app.outdir) / "versions" / version
            # A fresh interpreter prevents autodoc from reusing the latest modules.
            subprocess.run(
                [sys.executable, "-m", "sphinx", "-q", "-W", "-b", "html", str(target), str(output)],
                cwd=work,
                check=True,
                env=dict(os.environ, WAVELETML_DOC_ARCHIVE=version, PYTHONPATH=work),
            )
            if f"Version {version}" not in (output / "index.html").read_text(encoding="utf-8"):
                raise RuntimeError(f"Incorrect documentation version for {version}")
