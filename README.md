# Collective Behaviour - Sheep Herding Simulation

Team Members

- Mia Miletić - [dolouress]
- Anja Pijak - [anjapijak]
- Kristina Đukić - [kristina-djukic]
- Ana Nikolić - [Ana63250469]

Starting Point - Paper: Jadhav, V., et al. (2024). Collective responses of flocking sheep (Ovis aries) to a herding dog (border collie) - https://doi.org/10.1038/s42003-024-07245-8

## Project Description:
Our project will focus on reproducing and extending the agent-based sheep-herding model presented by Jadhav et al. (2024). The original model investigates the collective response of sheep to a herding dog, including interactions between individuals, flock cohesion, and directional coordination. We plan to recreate the simulation, analyze its behaviour, and compare selected results with those reported in the paper. Based on a review of related research, we will then introduce modifications to the original model to investigate how changes in individual behaviour or interaction rules influence the collective dynamics of the flock. Finally, we will evaluate the results through simulations and quantitative measurements. 

For our extension, we decided to focus on differences in how individual sheep respond to the herding dog. We plan to use fuzzy logic to make their responses depend on the distance from the dog and to introduce different sensitivity levels between sheep. We will then compare the original model with the modified versions to see how these changes affect the flock's collective behaviour.

## Project Plan - Milestones:

Milestone 1 - Research and initial implementation
- Review the original paper and relevant literature on collective behaviour.
- Recreate the original MATLAB model in Python and run baseline simulations.
- Analyse polarisation, cohesion, and elongation, and compare Python and MATLAB results using dog-to-rearmost-sheep distance, lateral offset, and three directional angles.
- Define the fuzzy-logic extension and prepare the first report.

Milestone 2 - Model verification and extension
- Validate the Python reproduction by comparing the distributions of all eight metrics with the MATLAB model.
- Implement fuzzy dog-avoidance responses with different sensitivity levels for individual sheep.
- Test the original, homogeneous fuzzy, and heterogeneous fuzzy models, and define the evaluation methodology using repeated simulations.
- Prepare the second report with implementation and verification details.

Milestone 3 - Experiments and conclusions
- Run experiments comparing the original, homogeneous fuzzy, and heterogeneous fuzzy models using the eight metrics.
- Add scenario D, in which fear spreads between neighbouring sheep (second fuzzy input).
- Investigate how individual sensitivity affects directional leadership and collective flock movement.
- Analyse the results, compare them with the original research, and discuss limitations.
- Prepare the final report, presentation, narrated simulation video, and GitHub documentation.

## Technology
Python, NumPy, SciPy, Matplotlib, MATLAB (reference implementation).


## Achieved Level
All three milestones were completed.

- **Milestone 1:** baseline reproduced in Python; all eight metrics computed;
  fuzzy extension defined and first report submitted.
- **Milestone 2:** Python reproduction verified against MATLAB; 1-input fuzzy
  dog-avoidance implemented (homogeneous scenario B and heterogeneous scenario
  C); verification methodology defined and second report submitted.
- **Milestone 3:** extended 3-input fuzzy controller (scenarios D, E, F, G);
  sensitivity sweep (H1, H3, M1, M2, M3); robustness analysis (alternative
  membership breakpoints and alternative sensitivity factors); statistical
  comparison with Holm-Bonferroni correction; leadership analysis; near vs far
  regime comparison; final report, presentation, and narrated simulation video.

## Scenarios

| Label | Description | Dataset |
|---|---|---|
| A | Original baseline (hard threshold, fixed rho_d = 1.0) | `scenario_a_m3.npz` |
| B | Homogeneous fuzzy, 1 input (dog distance) | `scenario_b_m3.npz` |
| C | Heterogeneous fuzzy, 1 input (sensitivities 0.8 / 1.0 / 1.25) | `scenario_c_m3.npz` |
| D | 3-input fuzzy: dog distance + flock position | `fuzzy_d_300.npz` |
| E | 3-input fuzzy: dog distance + neighbours | `fuzzy_e_300.npz` |
| F | 3-input fuzzy: dog distance + position + neighbours | `fuzzy_f_300.npz` |
| G | 3-input fuzzy + heterogeneous sensitivities | `fuzzy_g_300.npz` |
| H1 | Sensitivity profile: all 14 sheep = 0.5 | `sensitivity_h1.npz` |
| H3 | Sensitivity profile: all 14 sheep = 1.5 | `sensitivity_h3.npz` |
| M1 | Sensitivity profile: 5 × 0.5, 4 × 1.0, 5 × 1.5 | `sensitivity_m1.npz` |
| M2 | Sensitivity profile: 7 × 0.2, 7 × 1.8 | `sensitivity_m2.npz` |
| M3 | Sensitivity profile: 1 × 2.0, 13 × 0.8 | `sensitivity_m3.npz` |
| F_bp1 | Scenario F with 20/50/80 breakpoints | `fuzzy_f_bp1_300.npz` |
| F_bp2 | Scenario F with 5/50/95 breakpoints | `fuzzy_f_bp2_300.npz` |
| G_s1 | Scenario G with sensitivity 0.7 / 1.4 | `fuzzy_g_s1_300.npz` |
| G_s2 | Scenario G with sensitivity 0.9 / 1.1 | `fuzzy_g_s2_300.npz` |

