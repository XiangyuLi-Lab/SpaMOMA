# SpaMOMA

**Unifying and aligning spatial multi-omics slices via image-based feature matching**

<p align="center">
  <img src="./assets/architecture.png" width="800">
</p>


SpaMOMA is a computational framework for **unpaired spatial multi-omics slice alignment**.  

SpaMOMA designs a **coarse-to-fine alignment strategy** based on *test-time adaptation*, tailoring an image feature matching model to spatial pattern images (SPIs). This enables automated and high-precision alignment **without manual landmarks or matched molecular features across different omics modalities**.

Beyond alignment, SpaMOMA facilitates downstream analyses including:

- 📍 Coordinate-based omics-to-omics translation  
- 🧬 Multi-omics spatial domain identification  
- 🔬 Histology-guided spot resolution enhancement  

This scalable and robust framework lowers technical barriers for unpaired spatial multi-omics integration and paves the way for comprehensive multimodal tissue analysis.



## Installation

The pinned environment uses Python 3.9 and PyTorch 2.8.0. The standard training workflow requires a CUDA-capable GPU. Install R before installing the requirements, which include `rpy2` for downstream clustering. The `mclust` clustering option also requires the R package `mclust`; activate the environment containing both Python and R before starting Jupyter.

```bash
python -m pip install -r requirements.txt
```

Optional PRESENT utilities for genomic ranges and evaluation additionally require `genomicranges`, `IRanges`, `biocutils`, and `scib`. These utilities import their dependencies when called.

## Usage

Run Python from the repository root. Place your input datasets in `datasets/` and download the two official pretrained weight files into `SpaMOMA/check_points/`, following the [weight instructions](SpaMOMA/check_points/README.md). Input data, model weights, and generated outputs are excluded from Git.

For two RNA slices stored as AnnData files with spatial coordinates in `obsm["spatial"]`:

```python
from SpaMOMA.SpaMOMA import SpaMOMA

spamoma = SpaMOMA(save_dir="SpaMOMA_output/my_dataset")
spamoma.add_slice("reference", "datasets/reference.h5ad", feature="rna")
spamoma.add_slice("source", "datasets/source.h5ad", feature="rna")
spamoma.set_reference("reference")
spamoma.preprocess_input_slices()
spamoma.generate_imgs()
spamoma.train()
spamoma.align_slices()
```

Use `feature="img"` for an H&E image. Other supported feature types are `gene_activity_score`, `peak`, `protein`, and `metabolite`. Outputs are written under the selected `save_dir`; aligned coordinates are stored in `obsm["aligned_spatial"]` in the exported AnnData files under `alignment_output/`.

The tutorial notebooks use this same public API: preprocessing, SPI generation, dataset-local training, alignment, and optional downstream analysis. Their relative `datasets/` and `SpaMOMA_output/` paths assume the repository root is the working directory. When using notebooks from another checkout, start them with this release as the working directory and verify the imported source with `import SpaMOMA.SpaMOMA as api; print(api.__file__)`.

Histology-guided resolution enhancement uses pretrained torchvision ResNet50 weights. The first call downloads them into the PyTorch cache unless they are already cached. Its input `aligned_spatial` coordinates use `(column, row)` order in pixels of the supplied H&E image.

`SpaMOMA.train()` trains coarse for 100 epochs using the reference RGB and fine for 120 epochs using all RGBs in the same dataset, starting each expert from the official weights. Both stages run sequentially on one GPU by default. `SpaMOMA.align_slices()` uses their terminal weights for all source slices. It fits two full affine transforms with reflection candidates, cycle consistency and robust inlier selection, then exports the composed affine directly. The packaged settings are in [the training and alignment recipe](SpaMOMA/recipe.json).

The Python API can train both experts concurrently on one GPU.

```python
spamoma.train(parallel_mode="single_gpu", coarse_gpu=0)
```

The two workers share the selected GPU and write separate checkpoints. GPU indices refer to devices visible to the process. For two GPUs, use `parallel_mode=True, coarse_gpu=0, fine_gpu=1`.

### Training from existing RGB images

Save the following as `train_config.json`, replacing the paths with your dataset's RGB images:

```json
{
  "reference_path": "datasets/reference_RGB.png",
  "img_paths": ["datasets/reference_RGB.png", "datasets/source_RGB.png"],
  "output_dir": "SpaMOMA_output/my_dataset",
  "parallel_mode": false
}
```

```bash
python -m SpaMOMA.train --config train_config.json --dry-run
python -m SpaMOMA.train --config train_config.json
```

The dry run validates the configuration and prints the execution plan without loading a model. The CLI accepts the same `parallel_mode` values as the Python API.

### Code organization

| Module | Purpose |
| --- | --- |
| `SpaMOMA/SpaMOMA.py` | Public preprocessing, image generation, alignment, and downstream API |
| `SpaMOMA/train.py` | Dataset-local coarse/fine configuration and training CLI |
| `SpaMOMA/adaptation.py` | Augmented training pairs, optimization, validation, and resumable checkpoints |
| `SpaMOMA/utils/training_geometry.py` | Shared pixel-center conversions and correspondence classification targets |
| `SpaMOMA/utils/training_losses.py` | The selected classification, regression, region, quality, and spatial-distribution losses |
| `SpaMOMA/clean_teacher.py` | Coarse clean-view supervision |
| `SpaMOMA/reverse_views.py` | Fine bidirectional view generation |
| `SpaMOMA/alignment.py` | Correspondence selection and two full affine stages |
| `SpaMOMA/utils/matcher_cache.py` | Reuse of the dataset-local inference experts |
| `SpaMOMA/downstream_function/translation/` | Translation between aligned omics slices |
| `SpaMOMA/downstream_function/clustering/` | PRESENT, MISO, SpatialGlue, consensus clustering, and cross-slice label transfer |
| `SpaMOMA/downstream_function/resolution_enhancement/` | MAGIC denoising, H&E features, and expression imputation |

The released recipe is `teacher_reverse_quality120`, with C100/F120 by default. Each dataset uses its own independently adapted experts, and all of its source slices share their terminal checkpoints. The white-padding, signed RGB augmentation, and independent-view configurations describe the active method. Their RNG identifiers are retained for reproducibility.



## 📦 Datasets

### Public Datasets

**Mouse Hippocampus Dataset**  
https://singlecell.broadinstitute.org/single_cell/study/SCP1375/

**Mouse Olfactory Bulb Dataset**  
- Stereo-seq: https://github.com/JinmiaoChenLab/SEDR_analyses/tree/master/data  
- 10X Visium: https://www.10xgenomics.com/datasets/adult-mouse-olfactory-bulb-1-standard-1  

**Spatial CUT&Tag–RNA-seq Mouse Coronal Brain Dataset**  
https://web.atlasxomics.com/visualization/Fan  

**Stereo-CITE-seq Mouse Thymus Dataset**  
https://db.cngb.org/  

**Transcriptomics–Metabolomics Mouse Brain Dataset**  
https://data.mendeley.com/datasets/w7nw4km7xd/1  

**MISAR-seq Mouse Embryonic Brain Dataset**  
https://github.com/gpenglab/MISAR-seq  

**Xenium Human Breast Cancer Dataset**  
https://www.10xgenomics.com/products/xenium-in-situ/human-breast-dataset-explorer  



### Processed Data

Processed datasets used in our experiments are available at:

👉 https://pan.baidu.com/s/17K1cmxOPmhSvV6dG6gnafw?pwd=sjbx



## ✉️ Contact

If you have any questions or need support, please feel free to contact us:

📩 **Jianxing Zhang**  
24126421@bjtu.edu.cn
