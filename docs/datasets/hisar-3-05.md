# 05 · CreDE: credal deep ensemble

*Hisar-3, main study*


Notebook: [`05_crede_credal_ensemble.ipynb`](https://github.com/DaneshSelwal/Classification_Uncertainty_Quantification_Analysis/blob/main/examples/hisar_3mts_uncertainty_quantification/results/executed_notebooks/05_crede_credal_ensemble.ipynb)

*The full mathematics (assumptions, derivations, proofs, limits): [Credal methods](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/credal/) · [Deep ensembles](https://daneshselwal.github.io/Classification_Uncertainty_Quantification_Analysis/theory/ensembles/).*

## What this notebook does

**CreDE** (credal deep ensemble) builds credal sets and the uncertainty decomposition directly from the five ensemble members of notebook `03`. Nothing new is trained. CREDIT (`04`) *learns* to imitate the ensemble; CreDE *is* the ensemble. Comparing the two shows how much is lost by distillation.

## The maths

For each pixel, with members $p^{(1..5)}$:

$$
\ell_k = \min_m p^{(m)}_k, \qquad u_k = \max_m p^{(m)}_k, \qquad C(x) = \lbrace\, k : u_k \ge \max_j \ell_j \,\rbrace,
$$

$$
\text{TU} = \frac{H(\bar p)}{\log 8}, \qquad
\text{AU} = \frac{1}{5\log 8}\sum_m H\big(p^{(m)}\big), \qquad
\text{EU} = \text{TU} - \text{AU} \ \ (\text{the mutual information between prediction and member}).
$$

The predicted class is $\arg\max_k \bar p_k$. The worked example under notebook `03` applies here unchanged: TU 0.532, AU 0.509, EU 0.023, credal set $\lbrace1, 2\rbrace$.

## Mapping the whole scene

The members are run on every pixel of the 1733 × 2647 scene, in strips of 50 rows to limit memory. This produces maps of the predicted class and of AU, EU and TU, shown in the figure below. High-EU areas are where the members disagree. They point to land cover that the training blocks did not represent well, and are where more reference data would help most.

## Reading the results

The coverage of a credal set depends on how much the members disagree:

* If they agree on a wrong class, the set is a confident single wrong class.
* If they disagree, the set grows.

The coverage therefore tracks the ensemble's accuracy rather than a fixed target.

## Results on Hisar-3

<p class="table-caption" markdown="span">**Table 7.** CreDE. AU, EU and TU are normalised means over every pixel of the scene; coverage and size of the credal sets (interval dominance, **no coverage guarantee**) are on held-out pixels.</p>

| Backbone | AU | EU | TU | Credal coverage | Avg set size |
|---|---|---|---|---|---|
| AlexNet | 0.212 | 0.037 | 0.249 | 0.830 | 1.23 |
| GFNet | 0.089 | 0.052 | 0.141 | 0.947 | 1.16 |
| ViT | 0.179 | 0.079 | 0.258 | 0.956 | 1.28 |

<figure markdown="span">
  ![Figure 8](../../assets/hisar-3/fig10_credal_decomposition.png)
  <figcaption markdown="span">**Figure 8.** Uncertainty decomposition of the two credal methods. Total uncertainty (TU) splits into an aleatoric part (AU, noise in the data that more training cannot remove) and an epistemic part (EU, disagreement that comes from the model's limited knowledge).</figcaption>
</figure>

