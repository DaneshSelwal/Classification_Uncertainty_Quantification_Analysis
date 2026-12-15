# Conformal prediction

*Pavia Centre, example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.926 / 0.93 | 0.929 / 0.94 | 0.928 / 0.94 |
| RAPS | 0.935 / 0.99 | 0.943 / 0.97 | 0.945 / 0.96 |
| Class-conditional CP | 0.939 / 0.98 | 0.931 / 0.95 | 0.944 / 0.95 |
| Clustered CP | 0.940 / 0.99 | 0.938 / 0.95 | 0.933 / 0.94 |
| RC3P | 0.940 / 0.98 | 0.933 / 0.95 | 0.946 / 0.96 |

!!! note "Coverage below target"
    Coverage of all 15 method–backbone combinations ranges from 0.926 to 0.946, below the 0.95 target by more than the sampling error of the 18,520 evaluation pixels (about 0.002); only RC3P on ViT (0.946) comes within 0.005 of it. The shortfall comes from a few classes: with split CP on GFNet, *Asphalt* reaches 0.24, and on AlexNet *Self-Blocking Bricks* 0.27 and *Asphalt* 0.34. The likely reason is the spatial split: calibration and evaluation pixels come from different blocks, so they are not fully exchangeable. In the first run of this stage, with another training of the backbones, 2 of 15 combinations reached the target. The results are shown as the run produced them.

<figure markdown="span">
  ![Figure 4](../../assets/pavia-centre/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, AlexNet needs 0.9 classes per pixel on average, the other backbones 0.9 (GFNet), 0.9 (ViT). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/pavia-centre/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene.

<figure markdown="span">
  ![Figure 6](../../assets/pavia-centre/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels. The maps are the panels of the run's own figures, cut out unchanged: the run saved them smaller than the scene, so they cannot be redrawn pixel by pixel.</figcaption>
</figure>

