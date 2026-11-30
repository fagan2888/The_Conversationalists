# The_Conversationalists

We study how people steer conversations with language models, how those steering behaviors can be classified, and how steering relates to observed satisfaction and dissatisfaction. The numbered notebooks cover data preparation, annotation, classifier development, and episode-level analysis. [Notebook index](notebooks/README.md)

## Get the data

| Public source | What the project uses |
| --- | --- |
| [Microsoft WildFeedback](https://huggingface.co/datasets/microsoft/WildFeedback) | The `sat_dsat_annotation` configuration and `train` split for conversation structure and observed satisfaction and dissatisfaction. |
| [Ai2 WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | The `train` split for linking WildFeedback episodes to source conversations and recovering source metadata. |
| [Ai2 WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) | The `train` split for additional metadata and coverage. |

These sources are distributed under the Open Data Commons Attribution license. Retain the source revisions and attribution when sharing derivatives. [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/)

For the project's saved Parquet files, Gold and Silver annotations, partitioned model inputs, or trained classifiers, request the approved version from the project team through Deepnote or its private artifact store. Keep each original relative path under one work directory. Request the protected Gold Test release separately if you are reproducing final evaluation. [Data access and restore guide](data/README.md)

## Reproduce the WildFeedback analysis

Use Python 3.11 and create a virtual environment. The commands below use Bash. On Windows, start with `py -3.11 -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1`, then run the same `python` commands.

```bash
git clone https://github.com/fagan2888/The_Conversationalists.git
cd The_Conversationalists
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduce.txt
python -m ipykernel install --sys-prefix --name steering-repro
```

Set `HF_TOKEN` in the environment using a Hugging Face read token. The original 1.1.1 notebook checks that this variable is present. Store it outside the repository. [Hugging Face access tokens](https://huggingface.co/docs/hub/security-tokens)

```bash
python scripts/download_data.py wildfeedback --lock ../steering-work/datasets.lock.json
python scripts/run_notebooks.py --list
python scripts/run_notebooks.py --data-root ../steering-work --kernel steering-repro --skip-install --dataset-lock ../steering-work/datasets.lock.json 1.1.1 1.1.3
```

`download_data.py` records the exact upstream revision, configuration, and split in a lock file. Add `--download` to cache the source files before execution, or pass `--revision` to select a release. The WildFeedback default pins a published snapshot for repeat runs. The original Deepnote notebook did not record a WildFeedback revision, so the lock identifies this reproduction's input. The raw WildFeedback JSON alone is about 1.6 GB. Allow additional disk space for the Hugging Face cache and derived files. [Pinned WildFeedback revision](https://huggingface.co/datasets/microsoft/WildFeedback/commit/8b1a3e530b949d6aacfad6ba8912e209a05bc846)

The runner starts each notebook in the same work directory, in the order listed. The first notebook writes `1.1.1/final/episode_messages.parquet`, `episode_summary.parquet`, and `original_column_dictionary.csv`. The second reads the two Parquet tables and produces the descriptive plots and feedback analyses in the executed notebook. You can start at `1.1.3` if you already have approved copies of those two tables. Executed notebooks are saved under `../steering-work/executed/` by default. Keep that directory private because outputs can contain conversation rows.

Use `--dry-run` to check notebook selection and `--timeout` to change the per-cell time limit. For `2.5.1`, pass the exact notebook filename to select training or validation. `--skip-install` skips simple in-notebook package installation commands and uses the packages already in the selected kernel. [Runner](scripts/run_notebooks.py) · [Stage-specific environment for the commands above](requirements-reproduce.txt)

## Reproduce later stages with approved artifacts

| Stage | Where to start |
| --- | --- |
| 1.2 WildChat linkage | Use the prepared 1.1.1 and 1.1.4 artifacts and the approved linkage inputs and decisions from 1.2.1. The download script accepts `wildchat-1m` and `wildchat-4.8m` and defaults to the revisions recorded in the project scans. The linkage notebook streams data, so a full WildChat download is optional. |
| 1.3–1.4 Annotation and modeling inputs | Restore `1.2.4/final/integrated_pkw_user_turns.parquet` and the approved annotation and classification release. For 1.4.3, use the Gold and Silver classification tables, episode history, and handoff manifest from `1.4.1/final/`, together with the classical model table, split manifest, and handoff manifest from `1.4.2/final/`. Keep the original conversation-grouped splits. |
| 2 Classifiers and inference | Restore the approved `1.4.2/final/` release and `1.4.1/final/episode_history.parquet`. For classical training, the hash of `classical_modeling.parquet` must match `modeling_handoff_manifest.json`. Use each notebook's environment setup. ModernBERT training may require a compatible GPU and the corresponding PyTorch environment. The 2.4.1 packaging notebook generates the inference handoff used by later stages. |
| 3 Episode sequence analysis | Use the approved steering and feedback inference outputs and episode source artifacts named in the notebooks, starting at 3.1.1. |

Record both WildChat sources in the same lock file when preparing linkage inputs. The 1.2.1 notebook also needs the approved linkage decisions and its own package versions.

```bash
python scripts/download_data.py wildchat-1m --lock ../steering-work/datasets.lock.json
python scripts/download_data.py wildchat-4.8m --lock ../steering-work/datasets.lock.json
```

The public notebook snapshots include placeholders for restricted source blocks. To replay those cells, open the corresponding original in the authorized Deepnote project or export it privately and pass its folder with `--notebooks-dir`. Select privately exported notebooks by filename. For 2.3.1–2.3.3, also restore `steering_taxonomy_1_3.py` from the approved release and make its folder importable in the kernel. Some later notebooks use absolute Deepnote paths such as `/datasets/_deepnote_work`. Configure those paths in a private copy or run in the original environment. Match input releases, package versions, seeds, and split assignments before comparing results. [Notebook index and restricted block locations](notebooks/README.md)

The repository includes the source helpers for context reconstruction, ModernBERT input formatting, the 1.2 steering taxonomy, and plot styling. The runner adds the repository root to the kernel's Python import path. [Context helper](steering/context.py) · [ModernBERT input helper](steering/modernbert_inputs.py) · [Taxonomy](steering_taxonomy.py) · [Plot styling](project_branding.py)

To check a private Deepnote ZIP before restoring it, obtain the project's approved CSV inventory with `deepnote_path` and `bytes` columns. Pass `--prefix` if the ZIP wraps the files in a top-level folder. This check compares paths and file sizes. Verify checksums as described in the [data access and restore guide](data/README.md).

```bash
python scripts/verify_deepnote_archive.py ../steering-work/project.zip --manifest ../steering-work/manifest.csv
```
