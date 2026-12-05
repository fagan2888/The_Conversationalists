# Reproduction environments

Start with [requirements.txt](../requirements.txt) for the public WildFeedback
walkthrough in the [README](../README.md). Use Python 3.11 and a fresh virtual
environment for each later-stage profile. Install one profile with
`python -m pip install -r <file>`, then register a uniquely named kernel with
`python -m ipykernel install --sys-prefix --name <kernel-name>`. Pass that kernel
to the [notebook runner](../scripts/run_notebooks.py).

| Notebooks | Dependency file | Additional requirements |
| --- | --- | --- |
| 1.1.1 and 1.1.3 | [Public WildFeedback](../requirements.txt) | The upstream route needs a Hugging Face read token in `HF_TOKEN` and the revision recorded by the download script. Running 1.1.3 from prepared Parquet needs only the two files named in the [README](../README.md#start-with-prepared-wildfeedback-parquet-files). |
| 1.1.2, 1.1.4, 1.2.2, 1.2.4, 1.3.1–1.3.4, 1.3.6b, 1.3.8, and 1.4 | [Analysis tables](../requirements/analysis-tables.txt) | Restore the upstream stage tables. For 1.3.3, configure a Label Studio service and `LABEL_STUDIO_API_KEY` or use its manual export route. |
| 1.2.1 | [WildChat linkage](../requirements/wildchat-linkage.txt) | Use a separate environment. The recorded Datasets 5.1.0 requires PyArrow 24 or newer and Hugging Face Hub 1.31 or newer, while the public WildFeedback path uses Datasets 3.6.0, PyArrow 16.1.0, and Hub 0.32.4. [Datasets package metadata](https://pypi.org/pypi/datasets/5.1.0/json) |
| 1.3.6 and 1.3.7 | [vLLM](../requirements/annotation-vllm.txt) or [Transformers](../requirements/annotation-transformers.txt) | The notebooks select vLLM by default and record vLLM 0.33.0 in 1.3.7. Its CUDA build requires PyTorch 2.14.0 and a separate Linux GPU environment from the ModernBERT stages. The Transformers profile applies when the notebook selects that backend. [vLLM CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.33.0/requirements/cuda.txt) |
| 2.1.1, 2.3.1, 2.3.3, and 2.3.4 | [Classifiers](../requirements/classifiers.txt) | Match the recorded scikit-learn, SciPy, and joblib versions whenever loading saved models. Restore the approved taxonomy variant where the notebook calls for it. |
| 2.2.1–2.2.3 and 2.3.2 | [ModernBERT](../requirements/modernbert.txt) | The notebook environment records Transformers 5.23.0 and PyTorch 2.6 through 2.11 with a CUDA 12.8 wheel source. Install a platform-compatible PyTorch build and check CUDA before training. [PyTorch installer](https://pytorch.org/get-started/locally/) |
| 2.4.1 and 2.5.1 | [Inference](../requirements/inference.txt) | Restore the approved model bundle and its package versions. Altair and vl-convert regenerate the notebook's vector and static figures. |
| 3.1.1–3.1.4 and 3.2.2 | [Episode figures](../requirements/episode-figures.txt) | Restore approved input artifacts and original review cells where needed. The 3.1.4 and 3.2.2 source setup used Altair 6.3.0. |
| 3.2.1 | [Transitions](../requirements/transitions.txt) | NetworkX and Pyvis render transition networks from approved 3.1 outputs. |
| 3.3.1–3.4.1 | [Prospective outcomes](../requirements/prospective-outcomes.txt) | Restore the approved upstream releases for prospective data construction, modeling, held-out validation, and recommendation discovery. Match the training versions of model packages when loading serialized artifacts. |

The profiles list the directly used libraries for each group and use the
notebooks' recorded versions where applicable. A range indicates that the
snapshot leaves that version open or that the notebooks in the group differ.
Package resolution outside the public walkthrough varies by platform.
These profiles specify dependencies. The project's archived environment and model
metadata identify the exact versions required for a historical model run.

Install each profile before launching its kernel. The GitHub notebooks load
packages from that environment. The runner's `--skip-install` flag also handles
single-line install commands in privately restored originals. The 1.3.6 and
1.3.7 originals have additional Deepnote setup cells for their managed kernel.
The profiles use `scikit-learn` for `import sklearn`.

See the [data access guide](../data/README.md) for artifacts, paths, and
restricted evaluation access. The [notebook index](../notebooks/README.md)
links the checks, tables, and figures to their source notebooks.
