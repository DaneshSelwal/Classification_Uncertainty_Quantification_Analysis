# Conformal prediction

*372-Band Hyperspectral, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.980 / 4.31 | 0.949 / 6.71 | 0.932 / 1.31 |
| RAPS | 0.964 / 5.45 | 0.946 / 6.99 | 0.922 / 1.33 |
| Class-conditional CP | 0.815 / 3.15 | 0.934 / 2.45 | 0.896 / 3.54 |
| Clustered CP | 0.855 / 3.90 | 0.923 / 3.44 | 0.970 / 4.13 |
| RC3P | 0.837 / 3.10 | 0.945 / 2.65 | 0.907 / 2.95 |

<figure markdown="span">
  ![Figure 3](../../assets/372-band/fig03_conformal_summary.png)
  <figcaption markdown="span">**Figure 3.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.3 classes per pixel on average, the other backbones 4.3 (AlexNet), 6.7 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 4 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 4](../../assets/372-band/fig04_conformal_per_class.png)
  <figcaption markdown="span">**Figure 4.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this. Classes without held-out pixels are omitted (Class 1).</figcaption>
</figure>

Figure 5 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 82% (AlexNet), 98% (GFNet).

<figure markdown="span">
  ![Figure 5](../../assets/372-band/fig05_conformal_maps.png)
  <figcaption markdown="span">**Figure 5.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

