# Credal methods: CREDIT and CreDE

*Achla Multi-Temporal SAR, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [03 · Deep ensembles](hisar-3-03.md), [04 · CREDIT: credal distillation](hisar-3-04.md), [05 · CreDE: credal deep ensemble](hisar-3-05.md).


Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.781 | 4.51 |
| CreDE | GFNet | 0.821 | 1.12 |
| CreDE | ViT | 0.847 | 1.37 |
| CREDIT | AlexNet | 0.649 | 3.26 |
| CREDIT | GFNet | 0.781 | 1.01 |
| CREDIT | ViT | 0.703 | 1.55 |

<figure markdown="span">
  ![Figure 9](../../assets/achla-sar/fig09_credal_decomposition.png)
  <figcaption markdown="span">**Figure 9.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 10](../../assets/achla-sar/fig10_credal_maps.png)
  <figcaption markdown="span">**Figure 10.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble). The run saved these maps with smoothing, so they were read back using the purest pixel of each scene pixel; along class boundaries a pixel may differ from the run's map.</figcaption>
</figure>

