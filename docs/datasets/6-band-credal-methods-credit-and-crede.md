# Credal methods: CREDIT and CreDE

*6-Band Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [03 · Deep ensembles](hisar-3-03.md), [04 · CREDIT: credal distillation](hisar-3-04.md), [05 · CreDE: credal deep ensemble](hisar-3-05.md).


Credal methods output a *set of probability distributions* instead of one. This allows total uncertainty to be split into aleatoric uncertainty (noise in the data) and epistemic uncertainty (lack of knowledge of the model). CREDIT trains a single network with a credal output; CreDE builds the credal set from a deep ensemble.

In this run CREDIT and CreDE were trained for ViT only, and the coverage of the credal sets was not recorded; only the uncertainty decomposition is shown.

<figure markdown="span">
  ![Figure 10](../../assets/6-band/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 10.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

<figure markdown="span">
  ![Figure 11](../../assets/6-band/fig11_credal_maps.png)
  <figcaption markdown="span">**Figure 11.** Predicted classes with the pixels of high epistemic uncertainty (EU > 0.2, the run's threshold) in grey. Left: CREDIT (single network with credal output). Right: CreDE (credal set from a deep ensemble).</figcaption>
</figure>

