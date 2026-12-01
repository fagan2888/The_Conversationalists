# Data access and restore guide

The [Capstone Project: LLM Conversation Steering in Deepnote](https://deepnote.com/workspace/Test-6f84b2e8-6fab-4761-b9f8-9471c1f68812/project/Capstone-Project-LLM-Conversation-Steering-c696013f-f01d-400c-9417-6f75eadaef94) is the source for the project's data and generated artifacts. Request access from the project team. The [notebook index](../notebooks/README.md) lists the reviewed source snapshots and explains how to access their original blocks and figures.

## What to request

| Artifact | Access and use |
| --- | --- |
| WildFeedback and WildChat source datasets | Use the dataset cards below. Record the dataset revision used for each run. |
| Derived Parquet files, annotation ledgers, embeddings, and row-level predictions | Request a versioned copy from the project team through approved private storage. Preserve the stage-relative paths used by the notebooks. |
| Protected Gold Test and mixed-partition releases | Request through the project's separate evaluation access process. Use development-only extracts for training, preprocessing decisions, and exploratory analysis. Preserve the original 1.4.2 partition assignments. |
| Trained weights and preprocessing objects | Request the versioned artifact along with its code revision, configuration, seed, context policy, and decision thresholds. Load serialized objects from a trusted project copy. |

## Restore and verify a development workspace

1. Ask the project team for the approved files and access. For a complete private backup, use the ZIP download from the Deepnote project menu and store it in a private location outside the Git clone. Keep evaluation materials in a separately controlled location. The [Deepnote export guide](https://deepnote.com/docs/export-project) describes the project download.
2. Reconcile the export with the team's private inventory. Check file names and byte counts, calculate SHA-256 hashes, and verify those hashes after copying the files. Record each file's original path, checksum, storage version, and access class. Share credentials and signed download links through approved private channels.
3. Restore a small approved development slice first. Open the Parquet files and test the downstream notebook that reads them. Pass the restored project root as `--data-root` when running the GitHub notebooks and retain the relative stage directories.
4. Confirm that collaborators with the same access can repeat the restore. Use the original Deepnote project to review or restore restricted blocks and image assets in an authorized environment.

## Dataset attribution

The project uses [Microsoft WildFeedback](https://huggingface.co/datasets/microsoft/WildFeedback) for dialogue and satisfaction annotations, [Ai2 WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) for source linkage, and [Ai2 WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) for additional metadata. The dataset cards list the [Open Data Commons Attribution license](https://opendatacommons.org/licenses/by/1-0/). Document the upstream revisions and transformations. For a public database or derivative release, keep the source and license notices with the database. For publicly shared figures, tables, or other outputs, credit the source databases and link their license.

The database license covers the database rights. The underlying conversation content and project annotations can have additional access or redistribution terms. The team provides access to its derived artifacts through the approved project workspace. Fields such as geography, timestamps, client headers, and hashes can link records across releases.
