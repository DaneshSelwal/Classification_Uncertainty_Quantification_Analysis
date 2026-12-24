# References

The methods, models, data and tools this work builds on. Where a notebook adapts a method rather than
reproducing it exactly, the note after the reference says how.

<div class="references" markdown>

## Conformal prediction

1. Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.
   The foundation of conformal prediction and its finite-sample coverage guarantee.
2. Papadopoulos, H., Proedrou, K., Vovk, V. and Gammerman, A. (2002). Inductive confidence machines for
   regression. *ECML 2002*, LNCS 2430, 345–356. Split (inductive) conformal prediction, used in notebooks 01, 02, 07, 10, 11.
3. Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. and Wasserman, L. (2018). Distribution-free predictive
   inference for regression. *Journal of the American Statistical Association*, 113(523), 1094–1111.
4. Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle introduction. *Foundations and
   Trends in Machine Learning*, 16(4), 494–591. The quantile $\lceil (n+1)(1-\alpha) \rceil$ and the score
   $1 - p_y(x)$ as used in notebook 01.
5. Romano, Y., Sesia, M. and Candès, E. (2020). Classification with valid and adaptive coverage. *NeurIPS 33.*
   The APS score, used inside SACP (notebook 02).
6. Angelopoulos, A. N., Bates, S., Malik, J. and Jordan, M. I. (2021). Uncertainty sets for image classifiers
   using conformal prediction. *ICLR 2021.* RAPS (notebooks 01, 07, 10, 11).
7. Vovk, V. (2012). Conditional validity of inductive conformal predictors. *ACML 2012*, PMLR 25, 475–490.
   Class-conditional (Mondrian) conformal prediction.
8. Sadinle, M., Lei, J. and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error
   levels. *Journal of the American Statistical Association*, 114(525), 223–234.
9. Ding, T., Angelopoulos, A. N., Bates, S., Jordan, M. I. and Tibshirani, R. J. (2023). Class-conditional
   conformal prediction with many classes. *NeurIPS 36.* Clustered conformal prediction (notebooks 01, 10).
10. Shi, Y., Ghosh, S., Belkhouja, T., Doppa, J. R. and Yan, Y. (2024). Conformal prediction for class-wise
    coverage via augmented label rank calibration. *NeurIPS 37.* RC3P (notebooks 01, 10).
11. Huang, J., Xi, H., Zhang, L., Yao, H., Qiu, Y. and Wei, H. (2024). Conformal prediction for deep classifier
    via label ranking. *ICML 2024*, PMLR 235. SAPS (notebooks 07, 11).
12. Liu, K. *et al.* (2024). Spatial-aware conformal prediction for trustworthy hyperspectral image
    classification. arXiv:2409.01236; IEEE Xplore document [10960721](https://ieeexplore.ieee.org/document/10960721) (2025);
    code: [J4ckLiu/SACP](https://github.com/J4ckLiu/SACP). SACP (notebook 02).
13. Tawachi, Y. and Laufer-Goldshtein, B. (2025). Multi-dimensional conformal prediction. *ICLR 2025.*
    Code: [yamtawa/Multi-CP](https://github.com/yamtawa/Multi-CP), cloned and imported by notebooks 07 and 11.
    *Adaptation:* the notebooks use 7 classifier heads and combine their sets with a Bonferroni intersection.
    Spatial Multi-CP (notebook 11) additionally smooths each head's probabilities over a pixel neighbourhood,
    following the idea of [12].

## Ensembles, credal sets and uncertainty decomposition

14. Lakshminarayanan, B., Pritzel, A. and Blundell, C. (2017). Simple and scalable predictive uncertainty
    estimation using deep ensembles. *NeurIPS 30.* Notebook 03.
15. Depeweg, S., Hernández-Lobato, J. M., Doshi-Velez, F. and Udluft, S. (2018). Decomposition of uncertainty
    in Bayesian deep learning for efficient and risk-sensitive learning. *ICML 2018*, PMLR 80. The entropy
    split TU = AU + EU (notebooks 03–05).
16. Hüllermeier, E. and Waegeman, W. (2021). Aleatoric and epistemic uncertainty in machine learning: an
    introduction to concepts and methods. *Machine Learning*, 110, 457–506.
17. Troffaes, M. C. M. (2007). Decision making under uncertainty using imprecise probabilities.
    *International Journal of Approximate Reasoning*, 45(1), 17–29. Interval dominance, used to form credal
    sets (notebooks 04, 05).
18. Wang, K., Cuzzolin, F., Kudukkil Manchingal, S., Shariatmadar, K., Moens, D. and Hallez, H. (2024). Credal
    deep ensembles for uncertainty quantification. *NeurIPS 37.* CreDE (notebook 05). *Adaptation:* the
    credal intervals are the minimum and maximum of five standard ensemble members rather than the
    outputs of credal-set networks.
19. Wang, K., Cuzzolin, F., Moens, D. and Hallez, H. (2026). Credal ensemble distillation for uncertainty
    quantification. *AAAI 2026.* arXiv:2511.13766. CREDIT (notebook 04). *Adaptation:* the student learns the
    ensemble mean, lower bounds, interval widths and aleatoric uncertainty with KL and squared-error losses.

## Diffusion and domain adaptation (DAPM)

20. Du, Z. and Li, J. (2023). Diffusion-based probabilistic uncertainty estimation for active domain
    adaptation. *NeurIPS 36.* DAPM (notebooks 08–10). *Adaptation:* used without the active-learning loop; the
    target domain is the scene's unlabelled pixels, and uncertainty is the flip rate of 30 draws.
21. Ho, J., Jain, A. and Abbeel, P. (2020). Denoising diffusion probabilistic models. *NeurIPS 33.*
22. Kingma, D. P. and Welling, M. (2014). Auto-encoding variational Bayes. *ICLR 2014.*
23. Ganin, Y. *et al.* (2016). Domain-adversarial training of neural networks. *Journal of Machine Learning
    Research*, 17(59), 1–35. The gradient-reversal layer.

## Backbones and training

24. Krizhevsky, A., Sutskever, I. and Hinton, G. E. (2012). ImageNet classification with deep convolutional
    neural networks. *NeurIPS 25.* AlexNet.
25. Rao, Y., Zhao, W., Zhu, Z., Lu, J. and Zhou, J. (2021). Global filter networks for image classification.
    *NeurIPS 34.* GFNet.
26. Dosovitskiy, A. *et al.* (2021). An image is worth 16x16 words: transformers for image recognition at
    scale. *ICLR 2021.* ViT.
27. Ronneberger, O., Fischer, P. and Brox, T. (2015). U-Net: convolutional networks for biomedical image
    segmentation. *MICCAI 2015.* The skip connections of the ViT backbone.
28. Kingma, D. P. and Ba, J. (2015). Adam: a method for stochastic optimization. *ICLR 2015.*
29. Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019.* AdamW.
30. Duchi, J., Hazan, E. and Singer, Y. (2011). Adaptive subgradient methods for online learning and stochastic
    optimization. *Journal of Machine Learning Research*, 12, 2121–2159. Adagrad.
31. Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J. and Wojna, Z. (2016). Rethinking the inception
    architecture for computer vision. *CVPR 2016.* Label smoothing.

## Evaluation metrics

32. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological
    Measurement*, 20(1), 37–46. Cohen's κ.
33. Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather
    Review*, 78(1), 1–3.
34. Naeini, M. P., Cooper, G. and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using
    Bayesian binning. *AAAI 2015.* Expected calibration error.
35. Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks.
    *ICML 2017*, PMLR 70.

## Datasets

36. Baumgardner, M. F., Biehl, L. L. and Landgrebe, D. A. (2015). *220 band AVIRIS hyperspectral image data
    set: June 12, 1992 Indian Pine Test Site 3.* Purdue University Research Repository. doi:10.4231/R7RX991C.
    Indian Pines.
37. Pavia Centre and Pavia University: ROSIS sensor scenes acquired over Pavia, Italy, provided by
    Prof. Paolo Gamba, Telecommunications and Remote Sensing Laboratory, University of Pavia.
38. Hisar-3, Hissar-25, 6-Band, ETM-108, 372-Band, DIAS and Achla scenes: provided by the author's
    supervising professor, and published for these runs as Kaggle datasets under
    [kaggle.com/daneshselwal](https://www.kaggle.com/daneshselwal).

## Software and infrastructure

39. Abadi, M. *et al.* (2016). TensorFlow: a system for large-scale machine learning. *OSDI 2016.* With Keras
    (Chollet, F. *et al.*, 2015, [keras.io](https://keras.io)).
40. Harris, C. R. *et al.* (2020). Array programming with NumPy. *Nature*, 585, 357–362.
41. Virtanen, P. *et al.* (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python.
    *Nature Methods*, 17, 261–272.
42. Pedregosa, F. *et al.* (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning
    Research*, 12, 2825–2830. k-means and evaluation metrics.
43. McKinney, W. (2010). Data structures for statistical computing in Python. *Proc. 9th Python in Science
    Conference*, 56–61. pandas.
44. Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
45. Compute: [Kaggle Notebooks](https://www.kaggle.com/code) (GPU and CPU), run from the author's Kaggle accounts (daneshselwal, daneshjangra, sujalml). Hosting: [GitHub](https://github.com),
    [GitHub Pages](https://pages.github.com) and [Hugging Face](https://huggingface.co). Website:
    [MkDocs](https://www.mkdocs.org) with [Material for MkDocs](https://squidfunk.github.io/mkdocs-material/).

## Mathematics pages

Further sources used in [The mathematics of the study](theory/index.md).

46. Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal
    of the American Statistical Association*, 102(477), 359–378.
47. Kish, L. (1965). *Survey Sampling.* Wiley. The design effect of clustered samples.
48. Barber, R. F., Candès, E. J., Ramdas, A. and Tibshirani, R. J. (2023). Conformal prediction beyond
    exchangeability. *Annals of Statistics*, 51(2), 816–845.
49. Wang, K., Cuzzolin, F., Shariatmadar, K., Moens, D. and Hallez, H. (2025). Credal wrapper of model averaging
    for uncertainty estimation in classification. *ICLR 2025.* arXiv:2405.15047. The minimum–maximum
    construction used by notebooks 04 and 05.
50. De Campos, L. M., Huete, J. F. and Moral, S. (1994). Probability intervals: a tool for uncertain reasoning.
    *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems*, 2(2), 167–196.
51. Cuzzolin, F. (2022). The intersection probability: betting with probability intervals. arXiv:2201.01729.
52. Houlsby, N., Huszár, F., Ghahramani, Z. and Lengyel, M. (2011). Bayesian active learning for classification
    and preference learning. arXiv:1112.5745.
53. Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F. and Vaughan, J. W. (2010). A theory of
    learning from different domains. *Machine Learning*, 79, 151–175.
54. Han, X., Zheng, H. and Zhou, M. (2022). CARD: classification and regression diffusion models. *NeurIPS 35.*
55. Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12,
    595–600.

</div>
