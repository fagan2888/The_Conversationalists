# Regenerate report results and figures

Use the run instructions in the [README](../README.md). Each notebook contains the calculations and plotting code. Run the entire notebook in cell order so the plots use the same cohort, split, and model definitions as the reported results.

## WildFeedback report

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
