# Cross-domain evaluation of pretrained 3D tree detectors on airborne LiDAR

Evaluation code and aggregated results for the manuscript *Cross-Domain Evaluation of
Pretrained 3D Tree Detectors: Model Configuration and Evaluation Rules in Airborne LiDAR*,
by Manuel Josue Malla Campoverde, Walter Andrés Osorio-Tinitana (Universidad Técnica de
Machala), Jean-Matthieu Monnet (Univ. Grenoble Alpes, INRAE, LESSEM), Michele Dalponte
(Fondazione Edmund Mach) and Eduardo Tusa (Universidad Técnica de Machala).

Three public pretrained networks for tree instance segmentation (SegmentAnyTree,
ForestFormer3D, TreeLite3D) are applied without retraining to airborne laser scanning (ALS)
of 22 alpine plots in France and Italy, and compared with two classical methods tuned on each
plot (an adaptive 3-D mean shift, AMS3D, and a canopy height model watershed), plus the region
growing of Li et al. (2012) with lidR's default parameters as an untuned reference. The reference
is a field inventory of 1437 stems. Detections are matched one to one with stem positions
within 3.5 m inside the inventoried region, intervals come from resampling plots, and the
recall that a random detector would reach with the same number of detections is reported
as a chance floor.

## What is and is not here

This repository holds **code and aggregated results only**.

The ALS point clouds and the field inventories belong to INRAE (formerly IRSTEA) and the
Fondazione Edmund Mach and are **not redistributed here**, nor is anything from which tree
positions could be reconstructed: no point clouds, no per-tree inventory records and no
detection coordinates. Request the data from INRAE (Chamrousse) and the Fondazione Edmund
Mach (Pellizzano); every script reads it from the path given in `TREELEARN_DATA`.

The adaptive mean shift (AMS3D) is not redistributed either, neither its original code nor
the Python translation used in this study; both are available from E. Tusa on request. The
scripts that score it read its stored output from `ams_port/out/` under `TREELEARN_DATA`:
the runs of the study, the runs with crown ratios from the other site (`cross_site/`) and the
cluster tops used for the detection point check (`ams3d_apex.json`).

The Li et al. (2012) segmentation is a Python translation written for this study
(`analysis/li2012.py`). Its detections carry coordinates, so they are written to
`li2012_output/` (and `li2012_output_lm_radius/` for the check that reads R as the window
radius) under `TREELEARN_ROOT` and are not committed.

## Layout

```
analysis/   the evaluation: one protocol for every method
modal/      inference runners for the three networks and the watershed baseline
viewer/     exports of the per-plot reference used by the analysis, and a local viewer
figures/    scripts that write the rows of Tables 3 and A1, and the plot maps of Figure 3
results/    aggregated and per-plot numbers, no coordinates
```

## Where each result of the manuscript comes from

| Result | Scripts | Results file |
|---|---|---|
| Detection table: recall, precision, F1 and excess over chance, with intervals | `analysis/extra_analyses.py`, `figures/manuscript_tables.py` | `extra_analyses.json` |
| Paired differences against SegmentAnyTree, plain and stratified by site | `analysis/extra_analyses.py`, `analysis/paired_comparison.py` | `extra_analyses.json`, `paired_comparison.json` |
| Pooled results and paired differences without the largest plot (Chamrousse Premol, 372 trees) | `analysis/largest_plot_check.py` | `largest_plot_check.json` |
| Visibility strata and species, with the chance floor of each stratum (the code keeps the stratum keys `dominant`, `intermediate` and `suppressed`, which the manuscript calls high visibility, intermediate and low visibility) | `analysis/main_evaluation.py`, `analysis/extra_analyses.py`, `analysis/species_recall.py`, `analysis/species_table.py` | `main_evaluation.json`, `extra_analyses.json`, `species_recall.json` |
| Strata with other return thresholds and crown bases; chance floor with detections thrown around the stems | `analysis/strata_null_sensitivity.py` | `strata_null_sensitivity.json` |
| Matching with a height condition (|dh| <= 3 m, <= 30 % of field height, Eysn et al., Kaartinen et al., 3D distance), with its own chance floor | `analysis/height_matching.py` | `height_matching.json` |
| TreeLite3D: published and retuned clustering, leave one plot out and leave one site out | `analysis/treelite_results.py`, `analysis/extra_analyses.py`, `modal/run_treelite.py` | `treelite_evaluation.json`, `extra_analyses.json` |
| AMS3D chosen by its own protocol, by an oracle, and on the other plots of the same site or of both sites (Table 5 uses the site-stratified intervals of `classical_variants.py`; `review_checks.py` keeps the plain-resampling checks) | `analysis/classical_variants.py`, `analysis/review_checks.py`, `analysis/ams3d_grid.py` | `classical_variants.json`, `review_checks.json`, `ams3d_grid.json` |
| Watershed grid | `modal/watershed_sweep.py` | `watershed_sweep.json` |
| AMS3D and watershed grids rescored: F1 range within each plot, best fixed configuration, own, oracle and validated choices (other plots of both sites or of the same site) against SegmentAnyTree with site-stratified intervals, and the 7.5 cm diameter threshold | `analysis/classical_variants.py` | `classical_variants.json` |
| Matching tolerance, optimal assignment and scored region | `analysis/main_evaluation.py`, `analysis/review_checks2.py`, `modal/single_protocol_metrics.py` | `main_evaluation.json`, `consistent_results.json` |
| Chance floor by tolerance (40 replicates per plot) | `analysis/chance_floor.py --tolerances` | `chance_floor.json` |
| Crown Jaccard index | `analysis/crown_jaccard.py`, `modal/jaccard.py` | `crown_jaccard.json`, `jaccard.json` |
| Computing cost | `analysis/measure_runtimes.py`, `analysis/runtime_table.py` | `measure_runtimes.json`, `gpu_runtimes.json`, `runtime_summary.json` |
| Per-plot appendix table | `analysis/extra_analyses.py`, `figures/manuscript_tables.py` | `extra_analyses.json` |
| Each plot left out in turn, and plot-averaged metrics with their intervals | `analysis/plot_weighting_check.py` | `plot_weighting_check.json` |
| Chance floor with the random detections confined to the canopy (CHM of 2 m or more) or weighted by canopy height | `analysis/chance_floor_chm.py` | `chance_floor_chm.json` |
| Li et al. (2012) region growing with lidR's defaults, scored like the network instances | `analysis/li2012.py`, `analysis/li2012_evaluation.py` | `li2012_evaluation.json` |
| AMS3D with its crown ratios taken from the inventory of the other site | `analysis/ams3d_cross_site.py` | `ams3d_cross_site.json` |
| AMS3D scored at the top of each cluster instead of its centroid | `analysis/ams3d_apex_check.py` | `ams3d_apex_check.json` |
| Minimum instance size and detection point of SegmentAnyTree and ForestFormer3D | `analysis/postprocessing_sensitivity.py` | `postprocessing_sensitivity.json` |

Some files keep earlier or auxiliary versions of the same quantities: the intervals in
`main_evaluation.json` and `treelite_evaluation.json` resample plots without stratifying by
site, `watershed_sweep.json` scores with the older protocol that includes crown overlap, and
`strata_null_sensitivity.json` draws its own uniform floor. The numbers printed in the
manuscript come from `extra_analyses.json` (Table 3, Table A1), `treelite_evaluation.json`
(Table 4), `classical_variants.json` (Table 5), `main_evaluation.json` and
`chance_floor.json` (Table 6), `crown_jaccard.json` (Table 7) and `runtime_summary.json`
(Table 8); the height condition of Section 3.4 comes from `height_matching.json`, the
check without the largest plot in Section 3.1 from `largest_plot_check.json`, and the checks
of the last six rows of the table above from their own files.

`analysis/measure_runtimes.py` times the mean shift itself, so it needs the AMS3D
implementation, which is not here; its output is in `results/measure_runtimes.json`.

## Reproducing the numbers

Set up the environment once, with Python 3.10 (the results were produced with 3.10.11;
`requirements.txt` pins the package versions that reproduce them):

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Two variables locate what is not in the repository: `TREELEARN_DATA` points at the
directory that holds `IRSTEA_dataset/`, `trento_dataset/` and `ams_port/out/`, and
`TREELEARN_ROOT` at the one that holds each model's output folder (`sat_output_all/`,
`ff3d_output/`, `treelite_output/`). Both default to the clone and its parent. Set both: when
only `TREELEARN_DATA` is set, `modal/evaluation_core.py` (and with it `results_path()`,
`analysis/classical_variants.py` and `analysis/ams3d_cross_site.py`) looks next to the data,
while the other analysis scripts write next to the clone.

First rebuild the per-plot reference under `viewer/data/`. It is not committed, because
it carries tree positions, and everything downstream reads it:

```
python3 viewer/export_chm.py                  # canopy model, region and per-plot statistics
python3 viewer/export_trees.py                # inventory, detections, pairs and metrics
python3 viewer/patch_exports.py               # coverage, and the detections outside the region
python3 viewer/export_species.py              # species of every inventory tree
```

Then, in this order:

```
python3 analysis/gather_detections.py         # all five methods' detections in one file
python3 analysis/evaluate_ff3d.py             # ForestFormer3D, plot by plot
python3 analysis/treelite_results.py          # the TreeLite3D sweep and its chosen setting
python3 viewer/add_viewer_methods.py          # adds those two to the per-plot reference
python3 analysis/main_evaluation.py           # main counts, matching, region, tolerance, strata
python3 analysis/species_recall.py            # recall by species
python3 analysis/crown_jaccard.py             # crown overlap index
python3 analysis/paired_comparison.py         # paired differences against SegmentAnyTree
python3 analysis/chance_floor.py --tolerances # what a uniform detector recovers, per method and tolerance
python3 analysis/ams3d_grid.py                # the mean shift's 25 configurations per plot
python3 analysis/review_checks.py             # AMS3D choices, equivalence, optimal matching
python3 analysis/extra_analyses.py            # intervals, chance per plot and stratum, per-plot table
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
python3 analysis/runtime_table.py             # computing cost, CPU measured here and GPU from gpu_runtimes.json
python3 figures/manuscript_tables.py          # LaTeX rows of the detection and per-plot tables
```

Each script writes its result next to `TREELEARN_ROOT`, and reads the ones before it from
there, falling back to the copy published in `results/`. So you can run any single step
against the published inputs without rerunning the whole chain. The rows of Table 3 and
Table A1 are written by `figures/manuscript_tables.py`; the numbers of the other tables are
copied from the results files listed above. `figures/figure_plot_maps.py` draws the plot
maps of Figure 3 as a single image, which the manuscript splits into its ten panels; the
other figures and the site descriptors of Table 1 are not regenerated by this repository.
`analysis/postprocessing_sensitivity.py` adds its `october_check` block, which the manuscript
does not use, only if `full_analysis.json`, written by `modal/evaluation_core.py`, is present.

## The three networks

Run from the authors' released pipelines and weights:

- SegmentAnyTree: the authors' Docker image, with a fix to the export of results to LAS
  files that does not change the predictions (`modal/run_sat.py`).
- ForestFormer3D: the authors' inference repository and the weights deposited on Zenodo
  (`modal/download_ff3d_weights.py`, `modal/run_ff3d.py`). Run `modal/smoke_ff3d.py` first:
  it clones the repository into `modal/ff3d_repo/` at the commit given below, and
  `modal/run_ff3d.py` builds its image from that clone and refuses any other commit.
- TreeLite3D: the authors' repository on Pointcept 1.5.0 (`modal/run_treelite.py`). Its
  clustering radius and minimum proposal size were swept; the sweep is in the same file.

SegmentAnyTree and ForestFormer3D use their published defaults.

## Versions and seeds

- SegmentAnyTree: Docker image `donaldmaen/segment-any-tree:latest`, pinned in
  `modal/run_sat.py` and `modal/smoke_sat.py` to its digest
  `sha256:16480c4928ced11e4c51ec7d17318ab733d7e08345dc94a0ecb8b684f7887524`. The tag was last
  pushed on 14 January 2025, so this is the image pulled in September 2026.
- ForestFormer3D: repository `bxiang233/FF3D_inference` at commit
  `8159928c289ae18e6c7581ce73e2f6bfc4b6bae8`, which `modal/smoke_ff3d.py` checks out after
  cloning (`modal/run_ff3d.py` builds from that clone), built from its Dockerfile, with the
  weights of Zenodo record 16742708.
- TreeLite3D: repository `aldinorizaldy/TreeLite3D` at commit
  `4035bde43b86b0b08199739f5640b761f2f99b3a`, which `modal/run_treelite.py` checks out. The
  image of the study was built on 19 September 2026 from a shallow clone whose commit was not
  recorded; the commit is deduced from that date, as GitHub's push history has `main` at it
  from 13 August to 28 October 2026. It runs on the image
  `pointcept/pointcept:v1.5.0-pytorch1.11.0-cuda11.3-cudnn8-devel`.
- Li et al. (2012): ported from `li2012()` of lidR 4.3.4 with its default parameters. The local
  maximum step was read in `src/LAS.cpp` of `r-lidar/lidR` at commit
  `f40d4688ec926588e58f21db55d081525174159c`, the head of master on 14 December 2026 (that
  file last changed in commit `9356e4ea`, 25 March 2026). The port has no random step.
- Resampling: 2000 resamples of plots, stratified by site for the two sites together,
  seed 0 (`extra_analyses.py`, `classical_variants.py`, `largest_plot_check.py`,
  `height_matching.py`, `strata_null_sensitivity.py` and every check of the last six rows of
  the results table except `ams3d_apex_check.py`, which does not resample).
- Chance floor: 200 replicates per plot, seed 0, in `extra_analyses.py`, `height_matching.py`,
  `strata_null_sensitivity.py`, `chance_floor_chm.py`, `li2012_evaluation.py`,
  `ams3d_cross_site.py` and `postprocessing_sensitivity.py`; 40 in
  `chance_floor.py --tolerances`.

## License

Code released under the MIT License (`LICENSE`). The data are not covered by it.
