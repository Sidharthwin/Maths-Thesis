# Supplementary code

Scripts that produce every number in Section 1.3, Section 4, Section 6.3 and Appendix A of the paper.

## Requirements

Python 3.13, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1 (the versions used). Any recent versions should
give close but not necessarily bit-identical figures, because scikit-learn's optimiser can change between
releases. No GPU and no downloads are needed: the data set ships with scikit-learn.

## Files

- sim.py: the single-seed experiment (seed 0) behind Figures 1 to 5, Tables 1 and the figures in Section 1.3.
  Writes sim_out.json.
- sim2.py: the decision stage of Section 6.3 (Table 3), seed 0. Writes sim2_out.json.
- sim_seeds.py: repeats the experiment and the decision stage over N seeds (default 20) and prints mean,
  standard deviation, minimum, maximum and the seed-0 value. Writes seeds_out.json. Seed 0 reproduces the
  single run in the paper.

## Run

    python sim.py
    python sim2.py
    python sim_seeds.py 20

The 20-seed run takes about half a minute on a laptop CPU.

## Settings (also listed in Appendix A)

- Data: sklearn load_digits, 1,797 images of 8 by 8 pixels, pixel values divided by 16.
- Split for seed s: stratified, 898 train, then the remaining 899 split into 449 calibration and 450 test
  (random_state s, then s + 1).
- Model: MLPClassifier(hidden_layer_sizes=(128, 128), max_iter=600, random_state=s, alpha=1e-6). Other
  settings are scikit-learn defaults: ReLU, Adam, learning rate 0.001, batch size 200, tol 1e-4.
- Noise: test images only. X + Normal(0, sigma^2) added to every pixel, then clipped to [0, 1], with
  sigma 0.25 and 0.40 and generator numpy.random.default_rng(42 + s).
- Temperature scaling: one parameter T fitted on the clean calibration set by minimising negative log
  likelihood over [0.5, 20].
- ECE: 10 equal-width confidence bins. Brier score: sum over the 10 classes, averaged over images.
- Conformal prediction: split conformal on the clean calibration set, alpha = 0.1, temperature-scaled
  probabilities.
- Decision stage: wrong answer costs 1, human review costs 0.10 and the reviewer errs 2% of the time, so the
  rule answers when raw confidence is at least 0.88. Always escalating costs 0.12 per image.
