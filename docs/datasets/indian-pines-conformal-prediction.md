# Conformal prediction

*Indian Pines, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.947 / 6.92 | 0.957 / 12.42 | 0.955 / 9.41 |
| RAPS | 0.967 / 8.02 | 0.954 / 12.77 | 0.976 / 10.30 |
| Class-conditional CP | 0.885 / 8.81 | 0.960 / 8.29 | 0.943 / 8.73 |
| Clustered CP | 0.956 / 7.49 | 0.960 / 11.62 | 0.958 / 10.38 |
| RC3P | 0.892 / 7.95 | 0.941 / 7.23 | 0.947 / 6.95 |

<figure markdown="span">
  ![Figure 4](../../assets/indian-pines/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, AlexNet needs 6.9 classes per pixel on average, the other backbones 12.4 (GFNet), 9.4 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/indian-pines/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this. Classes without held-out pixels are omitted (Alfalfa, Grass-pasture-mo…, Oats, Stone-Steel-Towers).</figcaption>
</figure>

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 100% (AlexNet), 86% (GFNet), 95% (ViT).

<figure markdown="span">
  ![Figure 6](../../assets/indian-pines/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

