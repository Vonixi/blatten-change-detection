# Building change in Blatten after the ice-rock avalanche of 28 May 2025

Project for SDS320 Spatial Data Analytics, University of Zurich, autumn 2026. Raphael Knecht

On 28 May 2025 an ice-rock avalanche buried most of the village of Blatten (Lötschental, Switzerland). This project
trains a change detection model on neighbouring villages and uses it to find the buildings that were lost.

**Research question:** How well can a change detector trained only on single-date building labels identify the
buildings destroyed by the avalanche, using the swisstopo orthophotos of 19 and 30 May 2025?

**Main result:** The model finds 289 of 377 removed buildings and wrongly flags 33 of 191 standing ones
(F1 0.83, balanced accuracy 0.80). A simple comparison with cosine similarity reaches F1 0.46 and balanced
accuracy 0.60.

**[Open the interactive map](https://vonixi.github.io/blatten-change-detection/)** with a slider between 19 and 30 May 2025.

![Pre-event buildings assessed by the model](outputs/figures/03_building_assessment.png)

## Data

All data are open data from the Federal Office of Topography swisstopo, read through the
[STAC API](https://data.geo.admin.ch/api/stac/v1).

| Data | Used for |
|---|---|
| SWISSIMAGE 10 cm, 2023 (`ch.swisstopo.swissimage-dop10`) | training images |
| swissTLM3D buildings, release 2025-03 (`ch.swisstopo.swisstlm3d`) | training labels and buildings before the event |
| swissTLM3D buildings, release 2026-02 | reference after the event |
| Rapid Mapping orthophotos, 19 and 30 May 2025 (`ch.swisstopo.spezialbefliegungen`) | images before and after the event |

All images are averaged to 0.5 m (EPSG:2056). 72% of the Blatten area has data on both May dates.

## Method

1. **Training pairs.** There is only one image date with building labels. Following Zheng et al. (2021), two images of
   different places are used as "before" and "after". A pixel is change if it is a building in only one of them.
   Pairs of the same place with changed colours teach the model to ignore light and small shifts.
2. **Model.** FC-Siam-diff (Caye Daudt et al. 2018) with a pretrained ResNet18, trained with TorchGeo as in
   [L10, Training your own model](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/training-a-change-detector).
3. **Split by village.** Training: Ferden, Kippel, Lauchernalp (380 chips). Validation: Wiler (40). Test: Fafleralp (56).
   Blatten is never used for training or for choosing the threshold (0.02).
4. **Evaluation.** A building counts as *removed* if less than 20% of it is still mapped in the 2026 release, and as
   *detected* if at least 50% of it is flagged by the model.

## Repository structure

```
blatten-change-detection/
├── README.md
├── environment.yml          conda environment (sds320-env)
├── requirements-lock.txt    all package versions used
├── notebooks/               run in the order of their numbers
├── data/                    not in the repository, created by notebook 1
└── outputs/
    ├── figures/             figures from the notebooks
    ├── results/             change map, GIS files, evaluation tables, interactive map
    └── runs/                training logs, results table, selected model
```

## How to run

```bash
conda env create --file environment.yml
conda activate sds320-env
```

On an Intel Mac, put `SYSTEM_VERSION_COMPAT=0` in front of the first command. Otherwise pip may not find `pyproj` and
`pyogrio`. torch 2.2.2 is the last version for Intel Macs and needs `numpy<2`.

In VS Code or Jupyter, select the kernel **Python (sds320-env)**. Internet access is needed for notebook 1
(swisstopo STAC API) and for the basemaps of the interactive map.

| Notebook | Content | Course pages | Time |
|---|---|---|---|
| `01_data_swissimage_tlm_rapidmapping` | download, building masks, chips, split, check of the image pair | [L02](https://hendrikwulf.github.io/sds320-jb/book/lessons/l02/remote-sensing-data), L04 [masks](https://hendrikwulf.github.io/sds320-jb/book/lessons/l04/vector-to-raster-masks), [chips](https://hendrikwulf.github.io/sds320-jb/book/lessons/l04/tiling-and-image-chips) and [splits](https://hendrikwulf.github.io/sds320-jb/book/lessons/l04/quality-control-and-splits), [L10](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/change-types-and-challenges) | ~6 min |
| `02_train_change_detector` | training, test, threshold | [L10](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/training-a-change-detector) | hours on a CPU |
| `train_on_colab` | runs 01 and 02 on a Colab GPU with three seeds | [L10](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/training-a-change-detector) | ~50 min |
| `03_blatten_change_map` | change map for Blatten, evaluation, test of the 50% rule, GIS export | L10 [ChangeStar](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/changestar-workflow), [thresholds](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/thresholds-model-variants-and-exports) and [project transfer](https://hendrikwulf.github.io/sds320-jb/book/lessons/l10/project-transfer) | ~5 min |
| `04_interactive_map` | web map with a slider | [SDS210 L08](https://hendrikwulf.github.io/sds210-jb/book/l08-visualization/interactive-maps) | ~2 min |
| `05_cosine_similarity_baseline` | comparison with cosine similarity | [SDS210 Practical L9](https://hendrikwulf.github.io/sds210-jb/book/l09-raster-data/practical-l9) | ~5 min |

The selected model is included, so notebooks 3 to 5 run without training once notebook 1 has created the data.

## Results

| Method (19 May → 30 May) | Removed found | Standing flagged | F1 | Balanced accuracy | AUC |
|---|---:|---:|---:|---:|---:|
| **FC-Siam-diff** | 289 / 377 | 33 / 191 | **0.83** | **0.80** | **0.86** |
| Cosine similarity, scaled, Otsu | 121 / 377 | 25 / 191 | 0.46 | 0.60 | 0.57 |
| RGB difference, Otsu | 52 / 377 | 36 / 191 | 0.22 | 0.47 | 0.35 |
| Flag every building | 377 / 377 | 191 / 191 | 0.80 | 0.50 | 0.50 |

- **F1 alone is misleading.** Two thirds of the buildings were removed, so flagging all of them already gives 0.80.
- **The 50% rule is not critical.** With cut-offs from 10% to 60%, F1 stays at 0.82–0.84 (notebook 3).
- **Three training seeds** give a building F1 of 0.81 ± 0.02.
- **With SWISSIMAGE 2023 as the "before" image** F1 is 0.88, because it has no snow and looks like the training data.
- **Per pixel, F1 is only 0.44.** About 80% of the false-alarm area is away from any building: on debris, in the lake and on
  melting snow.
- **On the test area (Fafleralp, synthetic pairs)** pixel F1 is 0.75 for the selected model.

**Image version:** swisstopo replaced the 19 May image on 30 November 2026. The results above use the version downloaded on
20 November. With the new version, the model finds 291 of 377 removed buildings and wrongly flags 28 of 191 (F1 0.84, balanced
accuracy 0.81), and cosine similarity (scaled, Otsu) reaches F1 0.45. The conclusions stay the same.

## Limitations

- No training pair shows debris, mud, water or melting snow.
- Most missed buildings are small (59 of 88 are below 40 m²). Houses at the edge of the lake with visible roofs are also
  missed, although they count as destroyed on the Joint Damage Scale (Gupta et al. 2019). Other flooded houses are still
  mapped in 2026 and count as standing.
- The reference was revised in October 2025. Houses demolished after 30 May count as removed, damaged houses that are
  still mapped count as standing.
- 17 buildings at the edge of the 19 May image are left out.
- The test area has few buildings, so its score is uncertain.

## References

- Caye Daudt, R., Le Saux, B., & Boulch, A. (2018). Fully convolutional siamese networks for change detection. *ICIP*, 4063–4067. https://doi.org/10.1109/ICIP.2018.8451652
- Gupta, R., et al. (2019). xBD: A dataset for assessing building damage from satellite imagery. https://arxiv.org/abs/1911.09296
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics, 9*(1), 62–66. https://doi.org/10.1109/TSMC.1979.4310076
- Stewart, A. J., et al. (2025). TorchGeo: Deep learning with geospatial data. *ACM Transactions on Spatial Algorithms and Systems, 11*(4), 1–28. https://doi.org/10.1145/3707459
- Wulf, H. (2026). *Spatial data analytics (SDS320)*. University of Zurich. https://hendrikwulf.github.io/sds320-jb/
- Wulf, H. *Programming with spatial data (SDS210)*. University of Zurich. https://hendrikwulf.github.io/sds210-jb/
- Zheng, Z., Ma, A., Zhang, L., & Zhong, Y. (2021). Change is everywhere: Single-temporal supervised object change detection in remote sensing imagery. *ICCV*, 15173–15182. https://doi.org/10.1109/ICCV48922.2021.01491

Further sources are listed at the end of the notebooks. Data by swisstopo.

## AI statement

I used generative AI extensively during this project. The following statement documents this use with reference to the SDS320 [guidelines on AI use](https://hendrikwulf.github.io/sds320-jb/book/course/ai-integrity).

### Tools

- Claude Opus 5.5 (Anthropic), accessed through Claude Code
- GPT-6 Astra (OpenAI), accessed through ChatGPT/Codex
- GitHub Copilot, used occasionally for inline code suggestions in Visual Studio Code.
- DeepL Translate, for translating individual sentences.

### What AI was used for

ChatGPT/Codex helped me write and debug parts of the initial land-cover segmentation workflow.

I wrote substantial parts of the code myself, starting from workflows in the course notebooks and adapting them to my own data. I then used Claude Opus 5.5 to help refine, debug and extend my implementation for building change detection. When errors occurred, I provided error messages and relevant code for debugging assistance. I occasionally used inline code suggestions from GitHub Copilot in Visual Studio Code.

Claude also helped me:

- Improve the structure of the Jupyter notebooks and formulate explanatory text between code cells.
- Organise this README and identify relevant repository documentation based on materials from SDS210.
- Find potentially relevant literature. However, I conducted most literature searches myself using catalogues such as swisscovery.

AI assistance with notebook explanations and repository documentation was separate from its use for the report. 


I wrote the report myself and used Claude Opus 5.5 and DeepL Translate only to translate individual sentences and refine the language, without generating substantive content or developing the argument. I also used Claude to shorten the report to stay within the word limit. I critically evaluated all AI suggestions and made the final decisions on what to include in the report.

### What I did myself

- Came up with the topic, study area and looked for data, and developed the research question.
- Wrote substantial parts of the code and adapted the course workflows to my study area and data, using AI to help refine, debug and extend the implementation.
- Read relevant scientific literature and course material to understand the methods, inform implementation decisions and distinguish existing approaches from adaptations made in this project.
- Reviewed the code, interpreted the results and revised the accompanying text.

### How the results were checked

- Blatten was excluded from both training and threshold selection.
- The results were compared with an independent reference dataset (swissTLM3D 2026-02) and with simple baselines.
- Notebooks 1, 3, 4 and 5 were rerun from a clean copy of the repository. This revealed that swisstopo had replaced one input image, as described in the Results section.

These checks helped assess the workflow and its reproducibility, but do not guarantee that all errors were identified.

### Reflection and responsibility

I critically evaluated AI suggestions to the best of my knowledge. AI assistance enabled me to implement parts of the project that would have been difficult to complete independently within the available time. Writing and adapting the code myself, then reviewing AI suggestions, helped me understand the workflow. However, for components where I relied more heavily on generated code, I gained less practice implementing them independently from scratch.

I also recognise that generative AI has an environmental cost, including energy consumption. I did not quantify the footprint of my use.

I can explain the method, code and results, and I take full responsibility for the content of this repository and the report.
