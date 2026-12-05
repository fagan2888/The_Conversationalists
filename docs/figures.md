# Regenerate report results and figures

Use the run instructions in the [README](../README.md). Run the analysis
notebooks in cell order to recover the underlying results with the original
cohorts, splits, and model definitions.

## Capstone report v2

From the repository root in a Python 3.11 virtual environment, run the
following commands.

```sh
python -m pip install -r requirements/report-figures.txt
python scripts/render_report_figures.py --output-dir figures/report
```

The script draws all nine final report figures. The tracked
[aggregate input file](report_figure_inputs.json) records the values displayed
in Figures 2–9 at the report’s precision. Figure 1 uses the workflow diagram’s
node and arrow labels. Figures 1, 3–6, and 8 are redrawn and can differ in
spacing, type, or colors from the embedded Word images. Figures 2, 7, and 9 use
the original Matplotlib plotting layouts.

| Report figure | Output file | Source and inputs for recalculation |
| --- | --- | --- |
| 1. Project workflow | `figure-01-workflow.png` | The workflow layout in [the renderer](../scripts/render_report_workflow.py) follows the notebook dependency diagram through Stage III. The final chatbot box is a conceptual handoff. |
| 2. Cohort eligibility | `figure-02-cohort.png` | Notebooks 1.1.1 (`WF-03.08c`) and 1.2.4 (`WF-WC-02.04`) give the candidate, professional knowledge work, multi-prompt, and linked English-eligible task episode counts. Recalculating the final count requires the approved WildChat linkage. |
| 3. Human agreement by tactic | `figure-03-agreement.png` | Notebook 1.3.4 (`MERG-04.03` and `MERG-04.04`), 238 turns from 60 shared episodes. Use the approved `1.3.4/final/inter_annotator_agreement.json` for the eight tactic-level estimates and the overall reference line. |
| 4. Gold and Silver label comparison | `figure-04-gold-silver.png` | Notebook 1.3.8 (`GADJ-05.02` to `GADJ-05.04A`), 611 matched Train and Dev turns. Use the annotation complexity and macro F1 summaries from `1.3.8/final/evaluation/silver_gold_agreement_original_vs_adjudicated_v1_2_0.json`. |
| 5. Same-turn dissatisfaction sensitivity | `figure-05-same-turn-dsat.png` | Notebook 1.4.3 reports the raw and stratified Correction & Revision gaps on Silver Dev. Recalculate with the approved 1.4.1 and 1.4.2 releases. The final estimate uses the Human Gold distribution to weight comparable dialogue-state and episode-depth strata. |
| 6. Model comparison on human-reviewed Dev | `figure-06-dev-models.png` | Notebook 2.3.1 (`CMP-03.04A`), five models on the same 624 human-reviewed Dev turns. The display matrix comes from the report. Recalculate with the authorized comparison inputs and source. |
| 7. Protected Gold Test performance | `figure-07-gold-test.png` | Notebook 2.3.4 (`TEST-02.02A` and `TEST-02.02B`), 551 protected Test turns. Recalculate per-tactic and macro F1 with the frozen classifier and the separately approved evaluation release. |
| 8. Transition and repetition rates | `figure-08-repetition.png` | Notebook 3.2.1 (`TRN-01.05B` and `TRN-02.04`). Read the Correction & Revision row from the approved `transition_statistics.csv` and the two episode-length groups from `episode_length_repetition_summary.csv`. |
| 9. Later mean Aggravation after turn five | `figure-09-turn-five.png` | Notebook 3.1.4, the Train turn-five prospective presence comparison. Use the approved Stage III episode, steering, and detector-score releases. The comparison includes 8,399 episodes with at least one later turn scored. |

Use the [notebook index](../notebooks/README.md) for the original sources.
The [data access guide](../data/README.md) describes licensing, private
artifacts, and protected evaluation access. The checked-in chart inputs contain
aggregate counts and metrics.

## WildFeedback exploratory report

Run notebook 1.1.3 after 1.1.1, or restore the two 1.1.1 Parquet files before running 1.1.3. These sections in the [WildFeedback analysis notebook](../notebooks/1.1.3_Statistical_Analysis_Visual_Exploration_of_WildFeedback.ipynb) generate the tables and plots.

| Report figure | Notebook section |
| --- | --- |
| 1. Joint satisfaction and dissatisfaction on user turns | 1. Joint satisfaction and dissatisfaction |
| 2. Episode length by joint feedback outcome | 4. Episode length distributions by joint outcome |
| 3. Feedback prevalence and intensity by episode length | 6. Any-event prevalence versus feedback intensity |
| 4. Predictive comparison for structure and text | 11. Predictive experiment and information boundaries |
| 5. Precision and recall for text signals | 12. Precision and recall for text signals |
| 6. Feedback rates for correction and revision cues | 10. Transparent text cues and annotation reconstruction |
| 7. Words associated with concurrent SAT and DSAT recognition | 13. Words associated with concurrent annotation recognition |

Section 2 contains the attribute-association figure. Section 5 plots the spread of SAT and DSAT within length groups. Section 8 shows when first events appear.

Extract the static figures from the executed notebook. Output filenames include the originating notebook cell ID so each image can be traced to its code.

```bash
python scripts/export_figures.py ../steering-work/executed/1.1.3_Statistical_Analysis_Visual_Exploration_of_WildFeedback.executed.ipynb --output-dir ../steering-work/figures
```

## Capstone analysis and evaluation

| Analysis | Figure code |
| --- | --- |
| Original WildFeedback analytical population | [1.1.1](../notebooks/1.1.1_Establish_WildFeedback_Analytical_Population.ipynb), `WF-03.08c`. The interactive figure is written to `1.1.1/figures/wildfeedback-eligibility.html`. |
| Final English-eligible linked population | [1.2.4](../notebooks/1.2.4_Engineer_WildChat_Features_Finalize_Integrated_PKW_User-Turn_Dataset.ipynb), `WF-WC-02.04`. The interactive figure is written to `1.2.4/figures/english-eligible-pkw-episodes.html`. |
| Conversation depth and behavioral-feature distributions | [1.1.2](../notebooks/1.1.2_Audit_Conversation_Structure_and_Annotations.ipynb), `WF-02.02`, and [1.1.4](../notebooks/1.1.4_Engineer_WildFeedback_Behavioral_Features_Feedback_Outcomes.ipynb), `WF-03.02b`. |
| Taxonomy coverage and modeling partition prevalence | [1.3.1](../notebooks/1.3.1_Explore_Steering_Taxonomy_Viability.ipynb), `WF-ST-03.02`, and [1.4.2](../notebooks/1.4.2_Establish_Modeling_Splits_Validate_Data_Readiness.ipynb), `SPL-02.04B`. |
| Development annotation coverage, co-occurrence, DSAT, and context length | [1.4.3](../notebooks/1.4.3_Statistical_Analysis_Visual_Exploration_of_Classification_Data.ipynb), the coverage, label co-occurrence, descriptive DSAT, and episode depth plots. |
| Held-out classifier performance by tactic and uncertainty | [2.3.4](../notebooks/2.3.4_Validate_Selected_Classifier_on_Protected_Gold.ipynb), `TEST-02.02A`, `TEST-02.02B`, and `TEST-04.03B`. Reproducing these figures requires the authorized evaluation environment and held-out data. |
| Episode sequence, repetition, and transition summaries | [3.1.1–3.1.3 and 3.2.1](../notebooks/README.md), using the approved inference and sequence artifacts. |

The figure plan also used illustrations for proposed classifier and longitudinal analyses. Use the completed analysis outputs when reporting empirical results. Keep rendered notebooks and figures in the approved work directory if they contain conversation examples or record-level details.
