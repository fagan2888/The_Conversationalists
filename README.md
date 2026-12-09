# The_Conversationalists

We study how people steer conversations with language models, how those steering behaviors can be classified, and how steering relates to observed satisfaction and dissatisfaction. The numbered notebooks cover data preparation, annotation, classifier development, and episode-level analysis. [Notebook index](notebooks/README.md)

## Run in Deepnote

[Launch the full repository in Deepnote](https://deepnote.com/launch?url=https%3A%2F%2Fgithub.com%2Ffagan2888%2FThe_Conversationalists) to create a project in your own workspace with the notebooks, helper scripts, and dependency files. To open one notebook, choose **Launch** beside its title in the [notebook index](notebooks/README.md#notebooks).

For a first run with public data, start with **1.1.1** to download WildFeedback and prepare the episode tables, then run **1.1.3** to explore them. Use the full repository for this walkthrough so both notebooks share the same files. Follow the [setup instructions](#install-the-public-walkthrough-environment) and [public-data commands](#start-with-the-upstream-wildfeedback-dataset). For a smaller first run, [regenerate the report figures](#regenerate-the-final-capstone-report-figures) from the included aggregate data.

Later stages, including the Companion App, use saved models and intermediate datasets. The [data access guide](data/README.md) lists the releases to restore. Notebooks marked **restricted** in the index also require authorized source cells for a complete run.

## Get the data

| Public source | What the project uses |
| --- | --- |
| [Microsoft WildFeedback](https://huggingface.co/datasets/microsoft/WildFeedback) | The `sat_dsat_annotation` configuration and `train` split for conversation structure and observed satisfaction and dissatisfaction. |
| [Ai2 WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | The `train` split for linking WildFeedback episodes to source conversations and recovering source metadata. |
| [Ai2 WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | The `train` split for additional metadata and coverage. |

These sources are distributed under the Open Data Commons Attribution license. Retain the source revisions and attribution when sharing derivatives. [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)

For the project's saved Parquet files, Gold and Silver annotations, partitioned model inputs, or trained classifiers, request the approved version from the project team through Deepnote or its private artifact store. Keep each original relative path under one work directory. Request the protected Gold Test release separately if you are reproducing final evaluation. [Data access and restore guide](data/README.md)

## Run the code and reproduce report figures

### Regenerate the final capstone report figures

Create and activate a Python 3.11 virtual environment using the instructions
below. Then install the plotting dependencies and render from the repository
root.

```sh
python -m pip install -r requirements/report-figures.txt
python scripts/render_report_figures.py --output-dir figures/report
```

The command renders nine PNGs in report order, including the workflow diagram.
It uses the diagram layout in the renderer and the aggregate values in the
[report figure inputs](docs/report_figure_inputs.json). Rendering works from the
files in the clone. To recalculate those aggregates, follow the notebook and
input mapping in the [figure guide](docs/figures.md#capstone-report-v2) and use
the appropriate [data access steps](data/README.md). The figure guide identifies
the panels redrawn from the published values.

### Install the public walkthrough environment

Clone the repository and run the commands from its root.

```sh
git clone https://github.com/fagan2888/The_Conversationalists.git
cd The_Conversationalists
```

Use Python 3.11. In Bash:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

In Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If your Windows installation provides `python` instead of `py`, verify it is Python 3.11 with `python --version` and use `python -m venv .venv`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands.

In the activated environment:

```sh
python -m pip install --no-compile -r requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name steering-repro
python scripts/run_notebooks.py --list
python scripts/run_notebooks.py --check
```

`--check` validates the notebook files and compiles their Python cells. It reports how many snapshots require authorized originals. Use it before restoring data or starting a training run.

### Start with prepared WildFeedback Parquet files

If you have the approved 1.1.1 release, place `episode_messages.parquet` and `episode_summary.parquet` in `../steering-work/1.1.1/final/`. Change `--data-root` if you restored them under a different root. Notebook 1.1.3 reads those local files directly and needs neither a Hugging Face token nor a dataset lock.

```sh
python scripts/run_notebooks.py --data-root ../steering-work --kernel steering-repro 1.1.3
```

### Start with the upstream WildFeedback dataset

The pinned WildFeedback release is public. Run these commands with access to Hugging Face. If your environment uses an authenticated Hub session, you can set `HF_TOKEN` in your shell. Keep token values outside the repository.

```sh
python scripts/download_data.py wildfeedback --lock ../steering-work/datasets.lock.json
python scripts/run_notebooks.py --data-root ../steering-work --kernel steering-repro --dataset-lock ../steering-work/datasets.lock.json 1.1.1 1.1.3
```

`download_data.py` records the exact upstream revision, configuration, and split in a lock file. Add `--download` to cache the source files before execution, or pass `--revision` to select a release. The WildFeedback default pins a published snapshot for repeat runs. The original Deepnote notebook did not record a WildFeedback revision, so the lock identifies this reproduction's input. The raw WildFeedback JSON alone is about 1.6 GB. Allow space for the source download, the dataset cache at `../steering-work/.hf-datasets/`, and the derived files. If you override `HF_DATASETS_CACHE` on Windows, use a short cache path. [Pinned WildFeedback revision](https://huggingface.co/datasets/microsoft/WildFeedback/commit/8b1a3e530b949d6aacfad6ba8912e209a05bc846)

The runner starts the notebooks in the order listed. Notebook 1.1.1 writes `1.1.1/final/episode_messages.parquet`, `episode_summary.parquet`, and `original_column_dictionary.csv` under the data root.

### Export the WildFeedback figures

Either route saves the executed 1.1.3 notebook under `../steering-work/executed/`. Export its stored PNG and SVG figures:

```sh
python scripts/export_figures.py ../steering-work/executed/1.1.3_Statistical_Analysis_Visual_Exploration_of_WildFeedback.executed.ipynb --output-dir ../steering-work/figures
```

Keep executed notebooks private because their outputs can contain conversation rows.

Use `--dry-run` to preview the notebook order and `--timeout` to change the per-cell limit. For `2.5.1`, pass the exact filename to select the current combined detector, the standalone review utility, or one of the historical split snapshots. [Notebook runner](scripts/run_notebooks.py) · [Dependency profiles](docs/environments.md) · [Report results and figure code](docs/figures.md)

## Run the remaining notebooks

Run `--list` to find exact notebook filenames. Install each [stage's dependency profile](docs/environments.md) in a separate Python 3.11 environment and register a kernel for it. Start with the outputs from the preceding stage. Run `--dry-run` with the selected notebook IDs, data root, and kernel to check the execution plan before starting work.

For 1.1.2 and 1.1.4, use `requirements/analysis-tables.txt` and the completed 1.1.1 Parquet outputs. After activating that profile's environment, run:

```sh
python -m ipykernel install --sys-prefix --name steering-analysis
python scripts/run_notebooks.py --data-root ../steering-work --kernel steering-analysis 1.1.2 1.1.4
```

Restore authorized artifacts to a private data root for the remaining stages. The [data access and restore guide](data/README.md) explains how to obtain them and preserve their relative paths.

| Stage | Where to start |
| --- | --- |
| 1.2 WildChat linkage | Use the prepared 1.1.1 and 1.1.4 artifacts and the approved linkage inputs and decisions from 1.2.1. The download script accepts `wildchat-1m` and `wildchat-4.8m` and defaults to the revisions recorded in the project scans. The linkage notebook streams data, so a full WildChat download is optional. |
| 1.3–1.4 Annotation and modeling inputs | Restore `1.2.4/final/integrated_pkw_user_turns.parquet` and the approved annotation and classification release. For 1.4.3, use the Gold and Silver classification tables, episode history, and handoff manifest from `1.4.1/final/`, together with the classical model table, split manifest, and handoff manifest from `1.4.2/final/`. Keep the original conversation-grouped splits. |
| 2 Classifiers and inference | Restore the approved `1.4.2/final/` release and `1.4.1/final/episode_history.parquet`. For classical training, the hash of `classical_modeling.parquet` must match `modeling_handoff_manifest.json`. ModernBERT extraction and fine-tuning require a CUDA-capable host. The 2.4.1 notebook needs the matching frozen classifier, calibrated thresholds, and taxonomy before it can generate its inference handoff. |
| 2.5.1 Feedback detection | For frozen replay, restore the detector configuration and saved detector objects under `2.5.1/final/detectors/`, the detector grid under `2.5.1/final/validation/`, and the matching approved blinded-review sample and log under `2.5.1/intermediate/human_review/`. Select the combined notebook by exact filename. Use the authorized 2.5.1 Review original for the standalone review workflow. |
| 3 Episode and prospective analysis | Start at 3.1.1 with the approved steering and feedback inference outputs and episode source artifacts. Subsequent notebooks use the versioned sequence, score, benchmark, and prospective releases named in their input cells. Use the protected evaluation release for the final evaluation notebooks. |

For historical WildChat reproduction, use the team's approved linkage releases and source revisions. When preparing approved linkage inputs, record both WildChat sources in the same lock file and pass it with `--dataset-lock`. The 1.2.1 notebook also needs approved linkage decisions and a separate environment. [WildChat linkage dependencies](requirements/wildchat-linkage.txt)

```bash
python scripts/download_data.py wildchat-1m --lock ../steering-work/datasets.lock.json
python scripts/download_data.py wildchat-4.8m --lock ../steering-work/datasets.lock.json
```

For any notebook marked as restricted in the index, use its approved output release or run the corresponding original in an authorized workspace. To run a privately exported original, pass its folder with `--notebooks-dir` and select it by filename. Restore the approved `steering_taxonomy_1_3.py` for 2.3.1–2.3.3 and 2.4.1 when replaying the frozen v1.3 classifier. Put it under the data root or make its folder importable in the kernel. For the optional Label Studio upload in 1.3.3, set `LABEL_STUDIO_API_KEY` in the environment. The GitHub notebooks resolve stage paths from `--data-root`. Privately restored originals use their recorded workspace configuration. Match input releases, package versions, seeds, and split assignments before comparing results. [Notebook index and restricted block locations](notebooks/README.md)

### Verification status

The four WildFeedback notebooks, 1.1.1–1.1.4, completed on Windows with Python 3.11. The raw replay used the pinned WildFeedback snapshot and the analysis replay used the 1.1.1 Parquet handoff. The 1.3.2–1.3.4 annotation workflow also passed with its built-in simulated inputs.

`--check` covers the format and Python syntax of all notebook files, including historical snapshots. Full real-data replay of the remaining notebooks requires the release files and environments listed above. Verify them in the authorized workspace before relying on the resulting models or evaluation figures.

Install the stage profile listed in the environment guide before running later notebooks. [Environment guide](docs/environments.md)

The repository includes the source helpers for context reconstruction, ModernBERT input formatting, the 1.2 steering taxonomy, and plot styling. The runner adds the repository root to the kernel's Python import path. [Context helper](steering/context.py) · [ModernBERT input helper](steering/modernbert_inputs.py) · [Taxonomy](steering_taxonomy.py) · [Plot styling](project_branding.py)

To check a private Deepnote ZIP before restoring it, obtain the project's approved CSV inventory with `deepnote_path` and `bytes` columns. Pass `--prefix` if the ZIP wraps the files in a top-level folder. This check compares paths and file sizes. Verify checksums as described in the [data access and restore guide](data/README.md).

```bash
python scripts/verify_deepnote_archive.py ../steering-work/project.zip --manifest ../steering-work/manifest.csv
```

## License and attribution

Original project code is provided under the MIT License. Code and configuration adapted from outside the project carry source references next to the relevant implementation. The Python ignore rules credit GitHub's template in the file. Selected notebooks cite the source of the MASI distance and Krippendorff reliability methods inline. [MIT License](LICENSE) · [Python ignore rules](.gitignore)

The pretrained Qwen3-8B and ModernBERT-base models have their own Apache 2.0 terms. Keep those notices with any distributed model artifacts. Raw data, generated annotations, and project releases use the access and attribution terms in the data guide. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base) · [Data access and licenses](data/README.md)
