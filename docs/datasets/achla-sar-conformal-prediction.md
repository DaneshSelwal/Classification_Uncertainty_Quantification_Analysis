# Conformal prediction

*Achla Multi-Temporal SAR, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.966 / 3.73 | 0.976 / 3.73 | 0.955 / 8.56 |
| RAPS | 0.948 / 3.48 | 0.962 / 8.14 | 0.983 / 9.75 |
| Class-conditional CP | 0.919 / 3.93 | 0.935 / 5.87 | 0.929 / 5.88 |
| Clustered CP | 0.958 / 4.05 | 0.959 / 3.88 | 0.969 / 6.10 |
| RC3P | 0.918 / 2.30 | 0.934 / 5.93 | 0.953 / 4.41 |

<figure markdown="span">
  ![Figure 3](../../assets/achla-sar/fig03_conformal_summary.png)
  <figcaption markdown="span">**Figure 3.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, GFNet needs 3.7 classes per pixel on average, the other backbones 3.7 (AlexNet), 8.6 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 4 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 4](../../assets/achla-sar/fig04_conformal_per_class.png)
  <figcaption markdown="span">**Figure 4.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 5 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 77% (AlexNet), 94% (GFNet), 93% (ViT).

<figure markdown="span">
  ![Figure 5](../../assets/achla-sar/fig05_conformal_maps.png)
  <figcaption markdown="span">**Figure 5.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

