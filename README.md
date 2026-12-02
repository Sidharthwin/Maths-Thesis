# Maths-Thesis

# Can AI Know When It Is Wrong?

**Uncertainty, Calibration and Responsible Decisions**  
Research paper by **Sidharth Mishra** and **Unnati Jaiswal**

[Read the paper preview](paper_latex/paper_preview.pdf) · [View the LaTeX source](paper_latex/main.tex) · [Reproduce the experiments](paper_latex/code/README.md)

## Research question

Can an AI system identify predictions that are likely to be wrong and decide when to defer to a person? This paper studies how closely reported confidence matches observed accuracy, how those estimates change when the input data shifts, and how the costs of mistakes and human review affect the decision to answer.

## Experiment and findings

We trained a multilayer perceptron on scikit-learn’s handwritten digits dataset and evaluated it on clean and noisy test images. We studied temperature scaling, split conformal prediction, and a confidence threshold for routing uncertain predictions to human review.

| Measure | Result under heavy Gaussian noise |
| --- | --- |
| Accuracy and confidence | Accuracy fell from **97.8%** on clean images to **70.4%**, while mean confidence remained at **87.4%**. |
| Conformal prediction | Prediction sets included the correct digit in **45.3%** of cases, against **90%** nominal coverage. |
| Human review simulation | Threshold-based deferral cost **0.169** per image, compared with **0.120** for sending every case to review. |

The table shows the seed-0 results. Repeating the experiment across 20 random seeds showed the same overall patterns. In this experiment, distribution shift made confidence less reliable and reduced the effectiveness of decisions based on it.

## From uncertainty to decisions

The paper describes the **Mathematical Uncertainty-to-Decision Framework (MUDF)**, a conceptual synthesis that connects prediction, uncertainty estimation, decision costs, response selection, and human oversight. It also draws on selected passages from the Bhagavad Gita to reflect on judgment, equanimity, and human responsibility. MUDF remains untested in deployed systems.

## Repository contents

| Path | Contents |
| --- | --- |
| [`paper_latex/main.tex`](paper_latex/main.tex) | Manuscript source |
| [`paper_latex/figures/`](paper_latex/figures/) | Experimental figures |
| [`paper_latex/fig6_tikz.tex`](paper_latex/fig6_tikz.tex) | TikZ diagram of MUDF |
| [`paper_latex/code/`](paper_latex/code/) | Single-seed and multi-seed experiment scripts |

See the [LaTeX build instructions](paper_latex/README.md) to compile the manuscript with pdfLaTeX.
