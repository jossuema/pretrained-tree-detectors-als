# Pretrained 3D tree detectors on airborne LiDAR

Evaluation code and aggregated results for the manuscript

> **Cross-Domain Evaluation of Pretrained 3D Tree Detectors: Model Configuration and
> Evaluation Rules in Airborne LiDAR**
>
> Manuel Josue Malla Campoverde, Walter Andrés Osorio Tinitana, Jean-Matthieu Monnet,
> Michele Dalponte and Eduardo Tusa

Universidad Técnica de Machala (Ecuador); Univ. Grenoble Alpes, INRAE, LESSEM (France);
Fondazione Edmund Mach (Italy).

Three public pretrained networks for tree instance segmentation are applied, without
retraining, to airborne laser scanning (ALS) of 22 alpine plots and checked against a field
inventory of 1437 stems. They are compared with two classical methods tuned on each plot,
plus one untuned classical reference.

| | |
|---|---|
| **Networks** | SegmentAnyTree, ForestFormer3D and TreeLite3D, with their published weights |
| **Classical methods** | adaptive 3D mean shift (AMS3D) and canopy height model watershed, tuned on each plot; region growing of Li et al. (2012) with lidR's defaults, untuned |
| **Sites** | Chamrousse, France (7 plots, 894 stems) and Pellizzano, Italy (15 plots, 543 stems) |
| **Matching** | one detection per stem, greedy, within 3.5 m, inside the inventoried region (stem hull plus 1.5 m) |
| **Intervals** | 2000 resamples of plots, seed 0, stratified by site for the main results |
| **Chance floor** | recall of a random detector with the same number of detections, 200 replicates per plot |

## Contents

- [Main result](#main-result)
- [What is and is not here](#what-is-and-is-not-here)
- [Repository layout](#repository-layout)
- [Quick start without the data](#quick-start-without-the-data)
- [Reproducing every number](#reproducing-every-number)
- [Where each result of the manuscript comes from](#where-each-result-of-the-manuscript-comes-from)
- [Models, versions and seeds](#models-versions-and-seeds)
- [License and citation](#license-and-citation)

## Main result

Both sites pooled, matching tolerance 3.5 m (Table 3 of the manuscript), with 95% intervals
from resampling plots stratified by site. *Excess* is the recall above that of a random
detector with as many detections.

| Method | Recall | Precision | F1 | Excess over chance |
|---|---|---|---|---|
| SegmentAnyTree | **0.676** [0.612, 0.729] | 0.840 | **0.749** [0.703, 0.780] | **0.161** [0.122, 0.205] |
| AMS3D | 0.643 [0.591, 0.693] | 0.832 | 0.726 [0.690, 0.756] | 0.142 [0.109, 0.179] |
| ForestFormer3D | 0.611 [0.542, 0.662] | 0.840 | 0.707 [0.643, 0.744] | 0.133 [0.089, 0.171] |
| TreeLite3D (clustering retuned on these plots) | 0.564 [0.513, 0.645] | 0.693 | 0.622 [0.595, 0.655] | 0.056 [0.038, 0.082] |
| Watershed | 0.410 [0.369, 0.452] | **0.936** | 0.570 [0.528, 0.610] | 0.099 [0.072, 0.128] |

The values, the per-site rows and the per-plot table are in `results/extra_analyses.json`.

## What is and is not here

This repository holds **code and aggregated results only**.

| Not included | Why | How to get it |
|---|---|---|
| ALS point clouds and field inventories | they belong to INRAE (formerly IRSTEA) and the Fondazione Edmund Mach | on request, from INRAE (Chamrousse) and the Fondazione Edmund Mach (Pellizzano) |
| Detections, per-tree records, anything with tree positions | tree positions could be rebuilt from them | rebuilt by the scripts once you have the data |
| AMS3D: its original code and the Python translation used here | not ours to redistribute | on request, from E. Tusa |
| ForestFormer3D's inference repository | third-party code | cloned by `modal/smoke_ff3d.py` into `modal/ff3d_repo/` (see [The three networks](#the-three-networks)) |

The scripts read the data from the path in `TREELEARN_DATA`. The ones that score AMS3D read
its stored output from `ams_port/out/` under `TREELEARN_DATA`: the runs of the study, the
runs with crown ratios from the other site (`cross_site/`) and the cluster tops used for
the detection point check (`ams3d_apex.json`).

The Li et al. (2012) segmentation is a Python translation written for this study
(`analysis/li2012.py`). Its detections carry coordinates, so they are written to
`li2012_output/` (and `li2012_output_lm_radius/` for the check that reads R as the window
radius) under `TREELEARN_ROOT` and are not committed.

## Repository layout

```
analysis/   the evaluation of every method and every check of the manuscript
modal/      evaluation_core.py, the evaluation module that the analysis, viewer and figure
            scripts import (reference, scored region, strata, results_path); the runners of the three networks on Modal (run_*,
            smoke_*, download_*, prepare_treelite_data.py, patch_treelite.py); and the
            watershed sweep and other evaluators, which run locally
viewer/     exports of the per-plot reference used by the analysis, and a local viewer
figures/    the script that writes the rows of Tables 3 and A1, and a four-panel map figure
results/    aggregated and per-plot numbers, no coordinates
```

## Quick start without the data

Python 3.10 (the results were produced with 3.10.11; `requirements.txt` pins the versions
that reproduce them):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Four steps run on a fresh clone without the private data. They read the published inputs
in `results/`; the three JSON files they write are identical to those in `results/`, and the
LaTeX rows match Tables 3 and A1 of the manuscript:

```bash
mkdir -p out && export TREELEARN_ROOT=$PWD/out TREELEARN_DATA=$PWD/out
python3 analysis/largest_plot_check.py      # results without the largest plot -> out/largest_plot_check.json
python3 analysis/plot_weighting_check.py    # each plot left out, plot-averaged metrics -> out/plot_weighting_check.json
python3 analysis/runtime_table.py           # computing cost, Table 8 -> out/runtime_summary.json
python3 figures/manuscript_tables.py        # LaTeX rows of Tables 3 and A1 -> figures/tables/
```

`TREELEARN_ROOT` must be an existing folder. Every other step needs the private inputs (the
inventories, the model outputs, `all_detections.json`, `viewer/data/` or `ams_port/out/`)
and stops at once without them, except `viewer/export_clouds.py`, `viewer/pack_json_to_js.py`
and `analysis/evaluate_treelite.py`, which finish with empty output. `python3 analysis/li2012.py --test` runs its synthetic checks
first, which need no data, and then stops when it looks for the clouds.

## Reproducing every number

Two variables locate what is not in the repository:

- `TREELEARN_DATA`: the folder that holds `IRSTEA_dataset/`, `trento_dataset/` and
  `ams_port/out/`.
- `TREELEARN_ROOT`: the folder that holds each model's output (`sat_output_all/`,
  `ff3d_output/`, `treelite_output/`) and where the analysis scripts write their results.
  `modal/run_treelite.py` writes `treelite_output/` next to the clone whatever
  `TREELEARN_ROOT` says, and the outputs of SegmentAnyTree and ForestFormer3D are fetched
  from their Modal volumes by hand (`modal volume get`). The viewer exports write to
  `viewer/data/`, and `figures/manuscript_tables.py` to `figures/tables/`.

Both default to the clone and its parent. **Set both.** When only `TREELEARN_DATA` is set,
`modal/evaluation_core.py` (and with it `results_path()`, `analysis/classical_variants.py`,
`analysis/ams3d_cross_site.py`, `modal/watershed_sweep.py` and `modal/jaccard.py`) looks next
to the data, while the other analysis scripts
write next to the clone.

Each script writes its result in `TREELEARN_ROOT` and reads the ones before it from there,
falling back to the copy published in `results/`.

**1. Per-plot reference.** It goes to `viewer/data/`, which is not committed because it
carries tree positions; everything downstream reads it.

```bash
python3 modal/watershed_sweep.py              # the watershed's 16 configurations per plot and the one used
python3 viewer/export_chm.py                  # canopy model, region and per-plot statistics
python3 viewer/export_trees.py                # inventory, detections, pairs and metrics
python3 viewer/patch_exports.py               # coverage, and the detections outside the region
python3 viewer/export_species.py              # species of every inventory tree
```

**2. Detections of every method.**

```bash
python3 analysis/gather_detections.py         # all five methods' detections in one file
python3 analysis/evaluate_ff3d.py             # ForestFormer3D, plot by plot
python3 analysis/treelite_results.py          # the TreeLite3D sweep and its chosen setting
python3 viewer/add_viewer_methods.py          # adds those two to the per-plot reference
```

**3. Main evaluation.**

```bash
python3 analysis/main_evaluation.py           # main counts, matching, region, tolerance, strata
python3 analysis/species_recall.py            # recall by species
python3 analysis/crown_jaccard.py             # crown overlap index
python3 analysis/paired_comparison.py         # paired differences against SegmentAnyTree
python3 analysis/chance_floor.py --tolerances # what a uniform detector recovers, per method and tolerance
python3 analysis/tolerance_curve.py           # recall and chance floor from 2.0 to 5.0 m (Figure 6b)
python3 analysis/ams3d_grid.py                # the mean shift's 25 configurations per plot
python3 analysis/review_checks.py             # AMS3D choices, equivalence, optimal matching
python3 analysis/extra_analyses.py            # intervals, chance per plot and stratum, per-plot table
```

**4. Classical variants and robustness checks.**

```bash
python3 analysis/largest_plot_check.py        # pooled results without the largest plot
python3 analysis/classical_variants.py        # classical grids rescored, choice variants, diameter threshold
python3 analysis/strata_null_sensitivity.py   # other stratum thresholds, chance thrown around the stems
python3 analysis/height_matching.py           # matching with a height condition and its chance floor
python3 analysis/plot_weighting_check.py      # each plot left out in turn, plot-averaged metrics
python3 analysis/chance_floor_chm.py          # chance floor confined to the canopy
python3 analysis/li2012.py --workers 8        # Li et al. (2012) segments, window of lidR's code (li2012_output/, private)
python3 analysis/li2012.py --workers 8 --lm-radius  # check: R read as the window radius (li2012_output_lm_radius/, private)
python3 analysis/li2012_evaluation.py         # Li et al. (2012) scored with the same protocol
python3 analysis/ams3d_cross_site.py          # AMS3D with crown ratios from the other site
python3 analysis/ams3d_apex_check.py          # AMS3D scored at the top of each cluster
python3 analysis/postprocessing_sensitivity.py  # minimum instance size and detection point of the networks
```

**5. Cost and tables.**

```bash
python3 analysis/runtime_table.py             # computing cost: CPU from measure_runtimes.json, GPU from gpu_runtimes.json
python3 figures/manuscript_tables.py          # LaTeX rows of the detection and per-plot tables
```

Notes:

- `analysis/measure_runtimes.py` times the mean shift itself, so it needs the AMS3D
  implementation, which is not here; its output is in `results/measure_runtimes.json`.
- `analysis/postprocessing_sensitivity.py` adds its `october_check` block, which the
  manuscript does not use, only if `full_analysis.json`, written by
  `modal/evaluation_core.py`, is present.
- Not in the run order: `analysis/evaluate_treelite.py` and `modal/evaluate_sat.py` are
  earlier evaluators, superseded by `treelite_results.py` and `gather_detections.py`
  (`evaluate_treelite.py` writes a private `treelite_evaluation_with_xy.json`);
  `analysis/species_table.py` writes `analysis/species_table.json` (not committed, and not
  used by the manuscript); `analysis/review_checks2.py` prints two more checks after
  rerunning `review_checks.py`, which rewrites `review_checks.json`; and
  `modal/single_protocol_metrics.py` and `modal/jaccard.py` are earlier cross-checks of the
  protocol and of the crown index.
- The local viewer: `python3 viewer/build_viewer_data.py`, then
  `python3 viewer/add_viewer_methods.py` and `python3 viewer/pack_json_to_js.py`, then open
  `viewer/index.html`. `build_viewer_data.py` reruns the exports of step 1 and adds
  `export_clouds.py`, `add_instance_counts.py`, `export_crowns.py` and `pack_json_to_js.py`;
  its `export_trees.py` rewrites `trees.json` with three methods, so ForestFormer3D and
  TreeLite3D have to be added again afterwards. It needs the private data.
- The networks read their inputs from Modal volumes: the LAS files of the plots are copied
  with `modal volume put` to `treeseg-data` (SegmentAnyTree, see `modal/run_sat.py`) and to
  `ff3d-inputs` (ForestFormer3D, also read by `modal/prepare_treelite_data.py`).

## Where each result of the manuscript comes from

Results files are in `results/`. In the order of the manuscript:

| Manuscript | Result | Script(s) | Results file |
|---|---|---|---|
| Table 1 | trees per plot and returns per m² (computed by `gather_detections.py`, copied into `main_evaluation.json`); the first-return densities and the other rows are not computed here | `analysis/gather_detections.py`, `analysis/main_evaluation.py` | `main_evaluation.json` |
| Table 3, Section 3.1 | recall, precision, F1 and excess over chance, with intervals; rows written as LaTeX | `analysis/extra_analyses.py`, `figures/manuscript_tables.py` | `extra_analyses.json` |
| Section 3.1 | paired differences against SegmentAnyTree, plain and stratified by site (the 90% intervals are in the `all_plots` block of `largest_plot_check.json`) | `analysis/extra_analyses.py`, `analysis/paired_comparison.py`, `analysis/largest_plot_check.py` | `extra_analyses.json`, `paired_comparison.json`, `largest_plot_check.json` |
| Section 3.1 | results without the largest plot (Chamrousse Premol, 372 trees) | `analysis/largest_plot_check.py` | `largest_plot_check.json` |
| Section 3.1, Appendix A | each plot left out in turn; plot-averaged metrics | `analysis/plot_weighting_check.py` | `plot_weighting_check.json` |
| Sections 3.1 and 3.2 | chance floor around the stems (Gaussian) and confined to the canopy or weighted by canopy height | `analysis/strata_null_sensitivity.py`, `analysis/chance_floor_chm.py` | `strata_null_sensitivity.json`, `chance_floor_chm.json` |
| Section 3.1 | Li et al. (2012) with lidR's defaults, scored like the network instances | `analysis/li2012.py`, `analysis/li2012_evaluation.py` | `li2012_evaluation.json` |
| Section 3.2 | recall by visibility stratum and by species, chance floor of each stratum | `analysis/main_evaluation.py`, `analysis/extra_analyses.py`, `analysis/species_recall.py` | `main_evaluation.json`, `extra_analyses.json`, `species_recall.json` |
| Section 3.2 | intervals of the excess in each stratum, and other stratum thresholds | `analysis/strata_null_sensitivity.py` | `strata_null_sensitivity.json` |
| Table 4, Section 3.3 | TreeLite3D: published and retuned clustering, each site left out | `analysis/treelite_results.py`, `analysis/extra_analyses.py` (sweep run by `modal/run_treelite.py`) | `treelite_evaluation.json`, `extra_analyses.json` |
| Table 5, Section 3.3 | AMS3D chosen by its own protocol, by an oracle, on the other plots of the same site or of both sites; watershed grid rescored | `analysis/classical_variants.py`, `analysis/ams3d_grid.py`, `modal/watershed_sweep.py` | `classical_variants.json`, `ams3d_grid.json`, `watershed_sweep.json` |
| Section 3.3 | AMS3D with its crown ratios taken from the inventory of the other site | `analysis/ams3d_cross_site.py` | `ams3d_cross_site.json` |
| Section 4.4, Table 10 | recall with Pellizzano restricted to stems of 7.5 cm or more | `analysis/classical_variants.py` | `classical_variants.json` (`dbh_7_5`) |
| Table 6, Section 3.4 | (a) recall by assignment and tolerance, (c) precision by scored region; (b) excess over chance at 2.0 and 2.5 m (its 3.5 m column repeats Table 3) | `analysis/main_evaluation.py`, `analysis/chance_floor.py --tolerances`, `analysis/extra_analyses.py` | `main_evaluation.json`, `chance_floor.json`, `extra_analyses.json` |
| Section 3.4, Figure 6b | recall and chance floor at every tolerance from 2.0 to 5.0 m | `analysis/tolerance_curve.py` | `tolerance_curve.json` |
| Section 3.4 | matching with a height condition (height difference of 3 m or less, or 30% of the field height or less; the rules of Eysn et al. and of Kaartinen et al.; 3D distance), each with its own chance floor | `analysis/height_matching.py` | `height_matching.json` |
| Section 3.4 | AMS3D scored at the top of each cluster instead of its centroid | `analysis/ams3d_apex_check.py` | `ams3d_apex_check.json` |
| Section 3.4 | minimum instance size and detection point of SegmentAnyTree and ForestFormer3D | `analysis/postprocessing_sensitivity.py` | `postprocessing_sensitivity.json` |
| Table 7 | crown Jaccard index | `analysis/crown_jaccard.py` | `crown_jaccard.json` |
| Table 8 | computing cost | `analysis/measure_runtimes.py`, `analysis/runtime_table.py` | `measure_runtimes.json`, `gpu_runtimes.json`, `runtime_summary.json` |
| Table 10 | the numbers quoted in the checklist | as in the rows above | `classical_variants.json`, `main_evaluation.json`, `ams3d_apex_check.json`, `ams3d_cross_site.json`, `extra_analyses.json`, `height_matching.json`, `treelite_evaluation.json`, `crown_jaccard.json` |
| Table A1 | per-plot results and plot averages; rows written as LaTeX | `analysis/extra_analyses.py`, `figures/manuscript_tables.py` | `extra_analyses.json` |

The rows of Tables 3 and A1 are written by `figures/manuscript_tables.py`; the numbers of
Tables 4 to 8 are copied from the results files above. Tables 2 and 9 are text, Table 10
quotes numbers from the files in its row, and the other rows of Table 1 (heights, diameters,
species, sensors, first returns per m²) come from the inventories, the sensor documentation
and the clouds, outside these scripts. Three other numbers of the text are not computed
here either: the share of each tile outside the scored region (Section 3.4) and the
stem-to-crown offsets of Section 4.4.

**Figures.** The figures are not regenerated here; their panels were drawn with plotting
scripts kept outside this repository. The numbers behind them are here, except where noted:

| Figure | Data |
|---|---|
| 1 (study design) | none, it is a diagram |
| 2 (precision and recall per plot) | `extra_analyses.json`, per plot |
| 3 (maps of two plots) | needs the private reference; `figures/figure_plot_maps.py` draws a four-panel version from the same data (SegmentAnyTree and TreeLite3D in Chamrousse 4 and Pellizzano 8), not the published ten panels |
| 4 (strata and species) | recall by stratum in `extra_analyses.json` and `main_evaluation.json` (the 95% bars of panel a are not saved); species in `species_recall.json` |
| 5 (example trees per stratum) | needs the point clouds |
| 6 (TreeLite3D sweep and tolerances) | (a) `treelite_evaluation.json`, sweep; (b) `tolerance_curve.json`: its recall is the plotted one, but its chance floor is a separate run and differs from the plotted floor by up to 0.003, because the figure took the floor at 2.0, 2.5 and 3.5 m from `chance_floor.json` (40 replicates) and at the other tolerances from another 200-replicate simulation |
| 7 (configuration grids) | the F1 of each configuration is computed by `analysis/classical_variants.py` but not saved; `classical_variants.json` keeps its summaries |

Some files keep earlier or auxiliary versions of the same quantities: the intervals in
`main_evaluation.json` and `treelite_evaluation.json` resample plots without stratifying by
site, `watershed_sweep.json` scores with the older protocol that includes crown overlap,
`review_checks.json` keeps plain-resampling checks of the AMS3D choices (Table 5 uses the
site-stratified intervals of `classical_variants.json`), and `consistent_results.json`
(written by `modal/single_protocol_metrics.py`, three methods) and `jaccard.json` (written
by `modal/jaccard.py`) are earlier cross-checks. `strata_null_sensitivity.json` draws its
own uniform floor, so its uniform rows differ slightly from `extra_analyses.json` (0.134
against 0.131 for TreeLite3D in the high-visibility stratum).

In the JSON files the methods are keyed `SAT`, `AMS3D`, `FF3D`, `TreeLite3D` and `WS`, and
the strata `dominant`, `intermediate` and `suppressed`, which the manuscript calls high,
intermediate and low visibility.

## Models, versions and seeds

### The three networks

Run from the authors' released pipelines and weights on a cloud GPU (NVIDIA T4) through
[Modal](https://modal.com):

- **SegmentAnyTree**: the authors' Docker image, with a fix to the export of results to LAS
  files that does not change the predictions (`modal/run_sat.py`). Published defaults.
- **ForestFormer3D**: the authors' inference repository and the weights deposited on Zenodo
  (`modal/download_ff3d_weights.py`, `modal/run_ff3d.py`). Run `modal/smoke_ff3d.py` first:
  it clones the repository into `modal/ff3d_repo/` at the commit given below, and
  `modal/run_ff3d.py` builds its image from that clone and refuses any other commit.
  Published defaults.
- **TreeLite3D**: the authors' repository on Pointcept 1.5.0. `modal/download_treelite_weights.py`
  copies the weights and the sample data to a Modal volume, `modal/prepare_treelite_data.py`
  converts the plots to its input format, and `modal/run_treelite.py` builds the image (with
  the three changes of `modal/patch_treelite.py`: file naming, saving the input coordinates
  and which points were assigned) and runs the sweep of its clustering radius and minimum
  proposal size.

### Versions

| Component | Version |
|---|---|
| SegmentAnyTree | Docker image `donaldmaen/segment-any-tree:latest`, pinned to digest `sha256:16480c4928ced11e4c51ec7d17318ab733d7e08345dc94a0ecb8b684f7887524` in `modal/run_sat.py` and `modal/smoke_sat.py` |
| ForestFormer3D | `bxiang233/FF3D_inference` at commit `8159928c289ae18e6c7581ce73e2f6bfc4b6bae8`, built from its Dockerfile; weights of Zenodo record 16742708 |
| TreeLite3D | `aldinorizaldy/TreeLite3D` at commit `4035bde43b86b0b08199739f5640b761f2f99b3a`, on `pointcept/pointcept:v1.5.0-pytorch1.11.0-cuda11.3-cudnn8-devel` |
| Li et al. (2012) | ported from `li2012()` of lidR 4.3.4 with its default parameters |
| Python | 3.10.11, packages pinned in `requirements.txt` |

How each version was established:

- SegmentAnyTree: the tag `latest` was last pushed on 14 January 2025, so the digest above is
  the image pulled in September 2026.
- ForestFormer3D: `modal/smoke_ff3d.py` checks out the commit after cloning, and
  `modal/run_ff3d.py` builds from that clone.
- TreeLite3D: the image of the study was built on 19 September 2026 from a shallow clone
  whose commit was not recorded; the commit is deduced from that date, as GitHub's push
  history has `main` at it from 13 August to 28 October 2026. `modal/run_treelite.py` checks
  it out.
- Li et al. (2012): the local maximum step was read in `src/LAS.cpp` of `r-lidar/lidR` at
  commit `f40d4688ec926588e58f21db55d081525174159c`, the head of master on 14 December 2026
  (that file last changed in commit `9356e4ea`, 25 March 2026). The port has no random step.

### Seeds

- **Resampling**: 2000 resamples of plots, stratified by site for the two sites together,
  seed 0, in `extra_analyses.py`, `classical_variants.py`, `largest_plot_check.py`,
  `height_matching.py`, `strata_null_sensitivity.py`, `plot_weighting_check.py`,
  `chance_floor_chm.py`, `li2012_evaluation.py`, `ams3d_cross_site.py` and
  `postprocessing_sensitivity.py`. `ams3d_apex_check.py` does not resample.
- **Plain resampling**: 2000 resamples of plots, not stratified by site, seed 0, in
  `main_evaluation.py`, `treelite_results.py`, `species_recall.py`, `paired_comparison.py`,
  `review_checks.py` and `evaluate_ff3d.py`. The intervals of Figure 4b and the broadleaf
  minus conifer gap of Section 3.2 come from `species_recall.json`.
- **Chance floor**: 200 replicates per plot, seed 0, in `extra_analyses.py`,
  `height_matching.py`, `strata_null_sensitivity.py`, `chance_floor_chm.py`,
  `li2012_evaluation.py`, `ams3d_cross_site.py`, `postprocessing_sensitivity.py` and
  `tolerance_curve.py`; 40 in `chance_floor.py --tolerances`.

## License and citation

Code released under the MIT License (`LICENSE`). The data are not covered by it.

If you use this code, please cite the article; the reference will be added here once it is
published.
