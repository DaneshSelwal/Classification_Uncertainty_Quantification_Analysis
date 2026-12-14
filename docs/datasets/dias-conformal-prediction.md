# Conformal prediction

*DIAS (65 bands), example dataset*

!!! info "How the method works"
    The method, its maths and worked examples are explained on the main-study pages: [01 · Conformal prediction](hisar-3-01.md).


Conformal prediction replaces the single predicted class by a *set* of classes that contains the true class for at least 95% of pixels, a guarantee that needs only that calibration and evaluation pixels are exchangeable. Five variants are compared: split CP, RAPS (regularised adaptive sets), class-conditional CP (coverage per class), clustered CP (coverage per group of similar classes) and RC3P.

<p class="table-caption" markdown="span">**Table 3.** Empirical coverage / average set size on held-out pixels (target 0.95).</p>

| Method | AlexNet | GFNet | ViT |
|---|---|---|---|
| Split CP | 0.978 / 3.01 | 0.957 / 1.07 | 0.952 / 1.04 |
| RAPS | 0.952 / 4.08 | 0.958 / 1.08 | 0.949 / 1.07 |
| Class-conditional CP | 0.917 / 2.35 | 0.934 / 1.47 | 0.944 / 2.80 |
| Clustered CP | 0.948 / 2.68 | 0.950 / 1.13 | 0.949 / 1.06 |
| RC3P | 0.908 / 2.20 | 0.937 / 1.49 | 0.946 / 2.19 |

!!! note "Coverage below target"
    Class-conditional CP (all three backbones) and RC3P (AlexNet and GFNet) cover fewer pixels than the 0.95 target, by more than the sampling error of the evaluation set. The shortfall is concentrated in a few classes: with class-conditional CP on AlexNet, *Class 6* reaches 0.66 and *Class 5* 0.83. The likely reason is the spatial split: calibration and evaluation pixels come from different blocks, so they are not fully exchangeable, and methods that set one threshold per class are the most sensitive to this. Coverage also varies between trainings: in the first run of this stage, with another training of the same backbones, GFNet reached the target with both methods (0.950 and 0.952). The results are shown as the run produced them.

<figure markdown="span">
  ![Figure 4](../../assets/dias/fig04_conformal_summary.png)
  <figcaption markdown="span">**Figure 4.** Five conformal methods at target coverage 0.95. (a) fraction of held-out pixels whose prediction set contains the true class; the dashed line is the target. (b) the price paid for that coverage: the average number of classes in a set (smaller is more informative).</figcaption>
</figure>

Coverage is close to the target for most combinations. The informative difference is the set size: with split CP, ViT needs 1.0 classes per pixel on average, the other backbones 3.0 (AlexNet), 1.1 (GFNet). At equal coverage, smaller sets are more useful: they leave fewer candidate classes per pixel.

Figure 5 breaks split-CP coverage down by class.

<figure markdown="span">
  ![Figure 5](../../assets/dias/fig05_conformal_per_class.png)
  <figcaption markdown="span">**Figure 5.** Split conformal prediction, coverage computed separately for each class. Overall coverage can meet the target while individual classes fall short; class-conditional CP and RC3P are designed to fix exactly this.</figcaption>
</figure>

Figure 6 maps the sets over the whole scene. With split CP the share of pixels whose set holds more than one class is 80% (AlexNet), 18% (GFNet), 11% (ViT).

<figure markdown="span">
  ![Figure 6](../../assets/dias/fig06_conformal_maps.png)
  <figcaption markdown="span">**Figure 6.** Where the models are unsure, at 95% coverage. A pixel keeps its class colour when its prediction set holds a single class and turns grey when the set holds two or more. Top: split CP, which treats pixels independently. Bottom: SACP with a 5×5 window, which smooths the conformal scores over neighbouring pixels.</figcaption>
</figure>

