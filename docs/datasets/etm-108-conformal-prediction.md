# Conformal prediction

*ETM 108 Multispectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.949 / 2.83 | 0.975 / 2.20 | 0.970 / 5.02 |
| RAPS | 0.945 / 3.39 | 0.959 / 1.69 | 0.965 / 4.58 |
| Class-conditional CP | 0.942 / 3.41 | 0.947 / 3.44 | 0.959 / 4.09 |
| Clustered CP | 0.931 / 3.74 | 0.931 / 1.87 | 0.954 / 4.31 |
| RC3P | 0.957 / 3.30 | 0.950 / 2.93 | 0.953 / 3.40 |

<figure markdown="span">
  ![Figure 4](../../assets/etm-108/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 2.2 classes per pixel on average, the other backbones 2.8 (AlexNet), 5.0 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/etm-108/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 69% (AlexNet), 44% (GFNet), 91% (ViT).

<figure markdown="span">
  ![Figure 6](../../assets/etm-108/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

