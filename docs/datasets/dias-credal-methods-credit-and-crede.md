# Credal methods: CREDIT and CreDE

*DIAS (65 bands), example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [03 · Deep ensembles](hisar-3-03.md), [04 · CREDIT: credal distillation](hisar-3-04.md), [05 · CreDE: credal deep ensemble](hisar-3-05.md).


Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

<p class="table-caption" markdown="span">**Table 6.** Credal sets (interval dominance). These sets have **no coverage guarantee** and are shown for comparison with the conformal sets above.</p>

| Method | Backbone | Coverage | Avg set size |
|---|---|---|---|
| CreDE | AlexNet | 0.899 | 1.51 |
| CreDE | GFNet | 0.975 | 1.16 |
| CreDE | ViT | 0.986 | 1.41 |
| CREDIT | AlexNet | 0.862 | 1.29 |
| CREDIT | GFNet | 0.841 | 1.00 |
| CREDIT | ViT | 0.766 | 1.00 |

<figure markdown="span">
  ![Figure 10](../../assets/dias/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 11](../../assets/dias/fig11_credal_maps.png)
  <figcaption markdown="span">**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Top: CREDIT (single network with credal output). Bottom: CreDE (credal set from a deep ensemble).</figcaption>
</figure>

