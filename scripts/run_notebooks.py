"""Run checked-in notebooks with a chosen data root and Jupyter kernel."""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


REPO_ROOT = Path(__file__).resolve().parents[1]
PIP_INSTALL = re.compile(
    r"^(?:%pip|!pip)(?:[ \t]+-\S+)*[ \t]+install(?:[ \t]|$)"
)
REVISION = re.compile(r"[0-9a-f]{40}", re.IGNORECASE)


def select_notebook(selector, notebooks):
    exact = [path for path in notebooks if selector in (path.name, path.stem)]
    if exact:
        return exact[0]

    matches = [
        path for path in notebooks if path.stem.startswith(selector + "_")
    ]
    if not matches:
        raise ValueError(f"No notebook matches {selector!r}. Use --list.")
    if len(matches) != 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(
            f"{selector!r} matches multiple notebooks: {names}. "
            "Pass the exact filename."
        )
    return matches[0]


def has_restricted_cells(notebook):
    deepnote = notebook.get("metadata", {}).get("deepnote", {})
    return bool(deepnote.get("withheld_cell_count")) or any(
        metadata.get("withheld")
        or metadata.get("migration") == "withheld_inline_records"
        for cell in notebook["cells"]
        for metadata in [cell.get("metadata", {}).get("deepnote", {})]
    )


def read_notebook(path, *, allow_restricted=False):
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(notebook, dict) or notebook.get("nbformat") != 4:
        raise ValueError(f"{path.name} must be a Jupyter 4 notebook.")
    if not isinstance(notebook.get("cells"), list):
        raise ValueError(f"{path.name} is missing its cell list.")
    if not allow_restricted and has_restricted_cells(notebook):
        raise ValueError(
            f"{path.name} contains restricted placeholders. Use a private, "
            "authorized original with --notebooks-dir."
        )
    return notebook


def check_sources(paths):
    import ast

    try:
        import nbformat
        from IPython.core.inputtransformer2 import TransformerManager
    except ImportError:
        print(
            "Install the notebook runner dependencies in the README.",
            file=sys.stderr,
        )
        return 2

    transformer = TransformerManager()
    failures = 0
    restricted = 0
    code_count = 0
    for path in paths:
        location = path.name
        try:
            raw = read_notebook(path, allow_restricted=True)
            notebook = nbformat.from_dict(raw)
            nbformat.validate(notebook)
            restricted += has_restricted_cells(raw)
            for index, cell in enumerate(notebook.cells, 1):
                if cell.cell_type != "code":
                    continue
                location = f"{path.name}, cell {index}"
                source = transformer.transform_cell("".join(cell.source))
                compile(
                    source,
                    location,
                    "exec",
                    flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                    dont_inherit=True,
                )
                code_count += 1
        except SyntaxError as exc:
            print(f"{location}, line {exc.lineno}: {exc.msg}", file=sys.stderr)
            failures += 1
        except (OSError, ValueError, nbformat.ValidationError) as exc:
            print(f"{location}: {exc}", file=sys.stderr)
            failures += 1

    passed = len(paths) - failures
    print(f"Source checks passed for {passed}/{len(paths)} notebooks.")
    print(f"Compiled {code_count} code cells. Restricted snapshots: {restricted}.")
    return int(failures > 0)


def read_dataset_lock(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = manifest.get("datasets") if isinstance(manifest, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Dataset lock must contain a nonempty datasets map.")
    revisions = {}
    for repo, info in entries.items():
        revision = info.get("revision") if isinstance(info, dict) else None
        if not isinstance(revision, str) or not REVISION.fullmatch(revision):
            raise ValueError(f"Dataset {repo!r} requires a full revision SHA.")
        revisions[repo] = revision.lower()
    return revisions


def dataset_lock_cell(revisions):
    """Pin Hub metadata and dataset loads without changing split or config."""
    return f"""# Dataset revisions supplied by run_notebooks.py
from functools import wraps as _reproduction_wraps
from inspect import signature as _reproduction_signature

import datasets as _reproduction_datasets
from huggingface_hub import HfApi as _reproduction_HfApi

_reproduction_revisions = {revisions!r}


def _pin_dataset_revision(function, repo_argument):
    signature = _reproduction_signature(function)

    @_reproduction_wraps(function)
    def pinned(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        repo = bound.arguments.get(repo_argument)
        if isinstance(repo, str) and repo in _reproduction_revisions:
            expected = _reproduction_revisions[repo]
            requested = bound.arguments.get("revision")
            if requested not in (None, expected):
                raise ValueError(
                    f"Dataset {{repo}} requested revision {{requested!r}} "
                    f"while the dataset lock specifies {{expected}}."
                )
            bound.arguments["revision"] = expected
        return function(*bound.args, **bound.kwargs)

    return pinned


for _reproduction_method in ("load_dataset", "load_dataset_builder"):
    setattr(
        _reproduction_datasets,
        _reproduction_method,
        _pin_dataset_revision(
            getattr(_reproduction_datasets, _reproduction_method), "path"
        ),
    )

_reproduction_HfApi.dataset_info = _pin_dataset_revision(
    _reproduction_HfApi.dataset_info, "repo_id"
)
"""


def skip_inline_installs(notebook):
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        lines = []
        for line in source.splitlines(keepends=True):
            if PIP_INSTALL.match(line):
                if line.rstrip().endswith("\\"):
                    raise ValueError(
                        "--skip-install supports single-line pip commands."
                    )
                line = "# Suppressed by --skip-install: " + line
            lines.append(line)
        cell["source"] = "".join(lines)


def save_notebook(notebook, destination, nbformat):
    temporary = None
    try:
        with NamedTemporaryFile(
            dir=destination.parent, mode="w", encoding="utf-8", delete=False
        ) as stream:
            temporary = Path(stream.name)
            nbformat.write(notebook, stream)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_notebooks(plan, args, data_root):
    try:
        import nbformat
        from jupyter_client.kernelspec import NoSuchKernel
        from nbclient import NotebookClient
        from nbclient.exceptions import (
            CellExecutionError,
            CellTimeoutError,
            DeadKernelError,
        )
    except ImportError:
        print(
            "Install the notebook runner dependencies in the README.",
            file=sys.stderr,
        )
        return 2

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(REPO_ROOT), env.get("PYTHONPATH")) if value
    )

    for source, notebook, destination in plan:
        print(f"Running {source.name}", flush=True)
        try:
            notebook = nbformat.reads(json.dumps(notebook), as_version=4)
            nbformat.validate(notebook)
            client = NotebookClient(
                notebook,
                timeout=args.timeout,
                kernel_name=args.kernel,
                resources={"metadata": {"path": str(data_root)}},
            )
            client.execute(env=env)
            destination.parent.mkdir(parents=True, exist_ok=True)
            save_notebook(notebook, destination, nbformat)
        except (
            CellExecutionError,
            CellTimeoutError,
            DeadKernelError,
            NoSuchKernel,
            OSError,
        ) as exc:
            print(f"{source.name} failed: {exc}", file=sys.stderr)
            return 1
        print(f"Saved {destination}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", help="Notebook ID or filename")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List filenames")
    mode.add_argument("--dry-run", action="store_true", help="Show run plan")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check notebook format and Python syntax without executing cells",
    )
    parser.add_argument(
        "--notebooks-dir",
        type=Path,
        default=REPO_ROOT / "notebooks",
        help="Source directory, or a directory with authorized originals",
    )
    parser.add_argument(
        "--data-root", type=Path, help="Existing working directory for kernels"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Executed notebooks (default: ROOT/executed)",
    )
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel")
    parser.add_argument(
        "--timeout", type=int, default=3600, help="Seconds per code cell"
    )
    parser.add_argument(
        "--dataset-lock", type=Path, help="Hugging Face revision lock file"
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip single-line %%pip and !pip install commands",
    )
    args = parser.parse_args()

    notebooks_dir = args.notebooks_dir.resolve()
    available = sorted(path for path in notebooks_dir.glob("*.ipynb"))
    if not available:
        parser.error(f"No .ipynb files found in {notebooks_dir}")
    if args.list:
        for notebook in available:
            print(notebook.name)
        return 0
    if args.check:
        try:
            selected = (
                [select_notebook(name, available) for name in args.notebooks]
                if args.notebooks
                else available
            )
        except ValueError as exc:
            parser.error(str(exc))
        return check_sources(selected)
    if not args.notebooks:
        parser.error("Pass notebook IDs or filenames, or use --list.")
    if args.data_root is None or not args.data_root.is_dir():
        parser.error("--data-root must name an existing directory.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")

    data_root = args.data_root.resolve()
    output_dir = (args.output_dir or data_root / "executed").resolve()
    if output_dir.is_relative_to(notebooks_dir):
        parser.error("--output-dir must be outside the source directory.")
    try:
        revisions = (
            read_dataset_lock(args.dataset_lock) if args.dataset_lock else {}
        )
        plan = []
        for selector in args.notebooks:
            source = select_notebook(selector, available)
            notebook = read_notebook(source)
            if args.skip_install:
                skip_inline_installs(notebook)
            if revisions:
                notebook["cells"].insert(
                    0,
                    {
                        "cell_type": "code",
                        "id": "reproduction-dataset-lock",
                        "metadata": {},
                        "source": dataset_lock_cell(revisions),
                        "execution_count": None,
                        "outputs": [],
                    },
                )
            destination = output_dir / f"{source.stem}.executed.ipynb"
            plan.append((source, notebook, destination))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        print(f"Data root: {data_root}")
        for source, _, destination in plan:
            print(f"{source.name} -> {destination}")
        return 0
    return run_notebooks(plan, args, data_root)


if __name__ == "__main__":
    if sys.platform == "win32":
        import asyncio

        # Use a native selector for the Jupyter kernel's ZeroMQ sockets.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.exit(main())
