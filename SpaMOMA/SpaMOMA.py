import os

# Notebook imports may initialize CUDA before train() imports the shared entry.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import multiprocessing
from pathlib import Path
import squidpy as sq
import scanpy as sc
import anndata as ad
import numpy as np
from scipy import sparse
import math
import matplotlib.pyplot as plt
import pandas as pd
import anndata
from PIL import Image
import os
import cv2
import colorsys
from .utils.generate_domain_pic_tools import *
import random

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
import sys
from scipy.sparse import csr_matrix
import scanpy as sc
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.decomposition import TruncatedSVD
import STAGATE
import subprocess
import signal
import json

import os
import sys


from .utils.match_visual import show_affine_inliers
from .downstream_function.translation import translator

import random

random.seed(42)
np.random.seed(42)
cv2.setRNGSeed(42)
import torch

torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


class SpaMOMA:

    def __init__(self, save_dir):
        self.input_slice_dict = {}
        self.save_dir = save_dir
        self.reference_sample_id = None
        self.fine_epochs = None
        self.coarse_epochs = None
        self.training_result = None

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

    def add_slice(self, sample_id, raw_data_path, feature):

        if feature not in [
            "rna",
            "gene_activity_score",
            "peak",
            "protein",
            "metabolite",
            "img",
        ]:
            raise ValueError(f"Invalid feature type {feature}!")

        if len(self.input_slice_dict.keys()) == 0:
            self.reference_sample_id = sample_id

        slice_info = {
            "sample_id": sample_id,
            "raw_data_path": raw_data_path,
            "feature": feature,
        }
        self.input_slice_dict[sample_id] = slice_info

    def set_reference(self, sample_id):
        self.reference_sample_id = sample_id

    def _process_omics_slice(
        self,
        sample_id,
        svf_num=2000,
        hvf_num=3000,
        pseudo_color_key="pca",
        k_cutoff=7,
        graph_mode="KNN",
        rad_cutoff=150,
    ):
        info = self.input_slice_dict[sample_id]
        self.input_slice_dict[sample_id]["pseudo_color_key"] = pseudo_color_key
        feature = info["feature"]
        raw_data_path = info["raw_data_path"]
        adata = sc.read_h5ad(raw_data_path)
        print(f"preprocessing {feature} features...")
        if feature == "metabolite":
            sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=hvf_num)
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

            sq.gr.spatial_neighbors(adata, key_added="spatial")
            sq.gr.spatial_autocorr(adata, mode="moran")
            svg_list = adata.uns["moranI"]["I"].nlargest(100).index.tolist()

            combined_genes = list(set(svg_list))
            combined_genes = [
                gene for gene in adata.var.index if gene in combined_genes
            ]
            adata = adata[:, combined_genes]

            tfidf = TfidfTransformer()
            adata.X = tfidf.fit_transform(adata.X)

            svd_num = 100

            svd = TruncatedSVD(n_components=svd_num, random_state=42)
            new_mat = svd.fit_transform(adata.X)
            new_mat = csr_matrix(new_mat)

            adata_temp = sc.AnnData(
                X=new_mat,
                obs=adata.obs,
                obsm=adata.obsm,
                uns=adata.uns,
                var=pd.DataFrame(index=[f"PC{i+1}" for i in range(svd_num)]),
            )

        elif feature == "rna" or feature == "gene_activity_score":
            sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=hvf_num)

            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

            sq.gr.spatial_neighbors(adata, key_added="spatial")
            sq.gr.spatial_autocorr(adata, mode="moran")
            svg_list = adata.uns["moranI"]["I"].nlargest(svf_num).index.tolist()
            hvg_list = adata.var[adata.var["highly_variable"]].index.tolist()
            combined_genes = list(set(hvg_list) | set(svg_list))

            combined_genes = [
                gene for gene in adata.var.index if gene in combined_genes
            ]
            adata = adata[:, combined_genes]
            adata_temp = adata.copy()

        elif feature == "protein":
            adata_temp = adata.copy()

        elif feature == "peak":

            tfidf = TfidfTransformer()
            adata.X = tfidf.fit_transform(adata.X)

            svd = TruncatedSVD(n_components=100, random_state=42)
            new_mat = svd.fit_transform(adata.X)
            new_mat = csr_matrix(new_mat)

            adata_temp = sc.AnnData(
                X=new_mat,
                obs=adata.obs,
                obsm=adata.obsm,
                uns=adata.uns,
                var=pd.DataFrame(index=[f"PC{i+1}" for i in range(100)]),
            )

        if graph_mode == "KNN":
            STAGATE.Cal_Spatial_Net(adata_temp, model=graph_mode, k_cutoff=k_cutoff)
        elif graph_mode == "Radius":
            STAGATE.Cal_Spatial_Net(adata_temp, rad_cutoff=rad_cutoff)
        STAGATE.Stats_Spatial_Net(adata_temp)
        adata_temp = STAGATE.train_STAGATE(adata_temp, alpha=0, hidden_dims=[512, 30])
        adata_temp = sc.AnnData(adata_temp.obsm["STAGATE"])
        sc.pp.pca(adata_temp, n_comps=3)
        adata.obsm[pseudo_color_key] = adata_temp.obsm["X_pca"]

        return adata

    def _downsample_img(self, sample_id, n_clusters=5, gaussian_kernel=(15, 15)):
        raw_img_path = self.input_slice_dict[sample_id]["raw_data_path"]

        downsampled_img = image_to_color_blocks(
            img_path=raw_img_path,
            n_clusters=n_clusters,
            gaussian_kernel=gaussian_kernel,
            show_result=True,
        )
        self.input_slice_dict[sample_id]["processed_data"] = downsampled_img

    def preprocess_input_slices(self, params_dict={}):

        valid_sample_ids = set(self.input_slice_dict.keys())
        provided_sample_ids = set(params_dict.keys())
        invalid_sample_ids = provided_sample_ids - valid_sample_ids
        if invalid_sample_ids:
            raise ValueError(
                f"Invalid sample IDs provided: {invalid_sample_ids}. "
                f"Valid sample IDs are: {valid_sample_ids}"
            )

        for sample_id in self.input_slice_dict.keys():

            feature = self.input_slice_dict[sample_id]["feature"]
            if feature == "img":
                valid_params = ["gaussian_kernel", "n_clusters"]
                sample_params = params_dict.get(sample_id, {})
                filtered_downsample_params = {
                    k: v for k, v in sample_params.items() if k in valid_params
                }
                if sample_params.get("downsample", False) == True:
                    self._downsample_img(sample_id, **filtered_downsample_params)

            elif feature in [
                "rna",
                "gene_activity_score",
                "peak",
                "protein",
                "metabolite",
            ]:
                valid_params = [
                    "svf_num",
                    "hvf_num",
                    "pseudo_color_key",
                    "k_cutoff",
                    "graph_mode",
                    "rad_cutoff",
                ]
                sample_params = params_dict.get(sample_id, {})

                filtered_params = {
                    k: v for k, v in sample_params.items() if k in valid_params
                }
                processed_adata = self._process_omics_slice(
                    sample_id, **filtered_params
                )
                self.input_slice_dict[sample_id]["processed_data"] = processed_adata
                if not os.path.exists(f"{self.save_dir}/{sample_id}/"):
                    os.makedirs(f"{self.save_dir}/{sample_id}/")
                processed_adata.obs["batch"] = sample_id
                processed_adata.write(
                    f"{self.save_dir}/{sample_id}/processed_data.h5ad"
                )

    def generate_imgs(self, params_dict={}):
        valid_sample_ids = set(self.input_slice_dict.keys())
        provided_sample_ids = set(params_dict.keys())
        invalid_sample_ids = provided_sample_ids - valid_sample_ids
        if invalid_sample_ids:
            raise ValueError(
                f"Invalid sample IDs provided: {invalid_sample_ids}. "
                f"Valid sample IDs are: {valid_sample_ids}"
            )

        valid_visualize_params = [
            "max_distance_ratio",
            "interpolation_method",
            "gaussian_sigma",
        ]

        for sample_id in self.input_slice_dict.keys():
            os.makedirs(f"{self.save_dir}/{sample_id}/", exist_ok=True)

            data_info = self.input_slice_dict[sample_id]
            feature = data_info["feature"]
            sample_params = params_dict.get(sample_id, {})
            if feature == "img":
                if "processed_data" in data_info:
                    downsample_img = data_info["processed_data"]
                    img_save = cv2.cvtColor(downsample_img, cv2.COLOR_RGB2BGR)
                    save_path = f"{self.save_dir}/{sample_id}/RGB.png"
                    cv2.imencode(".png", img_save)[1].tofile(save_path)
                    self.input_slice_dict[sample_id]["SPI_path"] = os.path.abspath(
                        save_path
                    )
                    print(f"Color-quantized image saved to: {save_path}")
                else:
                    raw_img_path = self.input_slice_dict[sample_id]["raw_data_path"]
                    raw_img = cv2.imread(raw_img_path)
                    if raw_img is None:
                        raw_img = Image.open(raw_img_path).convert("RGB")
                        raw_img = np.array(raw_img)
                        img_save = cv2.cvtColor(raw_img, cv2.COLOR_RGB2BGR)
                    else:
                        img_save = raw_img
                    save_path = f"{self.save_dir}/{sample_id}/RGB.png"
                    cv2.imencode(".png", img_save)[1].tofile(save_path)

                    self.input_slice_dict[sample_id]["SPI_path"] = os.path.abspath(
                        save_path
                    )
                    print(
                        f"Original image saved to: {self.input_slice_dict[sample_id]['SPI_path']}"
                    )
            elif feature in [
                "rna",
                "gene_activity_score",
                "peak",
                "protein",
                "metabolite",
            ]:
                processed_adata = data_info["processed_data"]
                pseudo_color_key = data_info["pseudo_color_key"]

                filtered_visualize_params = {
                    k: v
                    for k, v in sample_params.items()
                    if k in valid_visualize_params
                }
                img, path = visualize_RGB(
                    processed_adata,
                    rgb_key=pseudo_color_key,
                    output_dir=f"{self.save_dir}/{sample_id}/",
                    **filtered_visualize_params,
                )
                processed_adata.write(
                    f"{self.save_dir}/{sample_id}/processed_data.h5ad"
                )
                self.input_slice_dict[sample_id]["SPI_path"] = os.path.abspath(path)
                print(
                    f"Img for {sample_id} is saved to {self.input_slice_dict[sample_id]['SPI_path']}"
                )

    def train(
        self,
        coarse_epochs=100,
        fine_epochs=120,
        batch_size=4,
        parallel_mode=False,
        coarse_checkpoint_save_step=None,
        fine_checkpoint_save_step=None,
        coarse_gpu=0,
        fine_gpu=None,
        run_id=None,
        seed=42,
        repeat_per_angle=None,
        expected_source_root=None,
        coarse_options=None,
        fine_options=None,
        **trainer_options,
    ):
        """Train two independent experts through the shared CLI implementation.

        By default the workers run sequentially. Use ``parallel_mode="single_gpu"``
        to run both workers concurrently on ``coarse_gpu`` (fine_gpu defaults to it).
        Use ``parallel_mode=True`` with distinct GPU indices for two-GPU training.
        Each stage starts from the original pretrained weights; fine does not
        inherit the coarse model or its optimizer.
        """
        from .train import build_training_configs, run_training

        if self.reference_sample_id not in self.input_slice_dict:
            raise ValueError("Set a valid reference slice before training")
        images = []
        for sample_id, info in self.input_slice_dict.items():
            if not info.get("SPI_path"):
                raise ValueError(
                    f"Slice {sample_id!r} has no SPI_path; call generate_imgs() first"
                )
            images.append(info["SPI_path"])
        self.coarse_epochs = coarse_epochs
        self.fine_epochs = fine_epochs
        config = build_training_configs(
            reference_path=self.input_slice_dict[self.reference_sample_id]["SPI_path"],
            img_paths=images,
            output_dir=self.save_dir,
            coarse_epochs=coarse_epochs,
            fine_epochs=fine_epochs,
            batch_size=batch_size,
            repeat_per_angle=repeat_per_angle,
            coarse_checkpoint_save_step=coarse_checkpoint_save_step,
            fine_checkpoint_save_step=fine_checkpoint_save_step,
            coarse_gpu=coarse_gpu,
            fine_gpu=fine_gpu,
            parallel_mode=parallel_mode,
            run_id=run_id,
            seed=seed,
            expected_source_root=expected_source_root,
            trainer_options=trainer_options,
            coarse_options=coarse_options,
            fine_options=fine_options,
        )
        self.training_result = {"status": "running", "stages": {}}
        try:
            self.training_result = run_training(config)
        except BaseException as error:
            self.training_result = {
                "status": (
                    "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                ),
                "stages": {},
                "error": f"{type(error).__name__}: {error}",
            }
            raise
        return self.training_result

    def load_images(self, image_path1, image_path2):

        image0 = cv2.imread(image_path1)
        image1 = cv2.imread(image_path2)

        if image0 is None or image1 is None:
            raise FileNotFoundError("Failed to load images, check file paths")

        image0 = cv2.cvtColor(image0, cv2.COLOR_BGR2RGB)
        image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)

        return image0, image1

    def align_slices(
        self,
        coarse_weights_path=None,
        fine_weights_path=None,
        visualize_correspondences=False,
        seed=42,
        expected_source_root=None,
        dinov2_path=None,
        inference_resolution=560,
        alignment_options=None,
    ):

        if not os.path.exists(f"{self.save_dir}/alignment_output/"):
            os.makedirs(f"{self.save_dir}/alignment_output/")

        sample_id_ref = self.reference_sample_id
        sample_id_src_list = [
            sid for sid in self.input_slice_dict.keys() if sid != sample_id_ref
        ]

        if not sample_id_src_list:
            raise ValueError(
                f"sample_id_src_list is empty after filtering reference ID '{sample_id_ref}'! Check if input_slice_dict has other samples."
            )

        from .train import (
            assert_source_root,
            resolve_checkpoint,
            resolve_dinov2_path,
            seed_inference,
        )

        assert_source_root(expected_source_root)
        coarse_weights_path = resolve_checkpoint(
            "coarse", coarse_weights_path, self.training_result, self.save_dir
        )
        fine_weights_path = resolve_checkpoint(
            "fine", fine_weights_path, self.training_result, self.save_dir
        )
        coarse_dinov2_path = resolve_dinov2_path(
            dinov2_path, self.training_result, {"coarse": coarse_weights_path}
        )
        fine_dinov2_path = resolve_dinov2_path(
            dinov2_path, self.training_result, {"fine": fine_weights_path}
        )
        if (
            not isinstance(inference_resolution, int)
            or inference_resolution <= 0
            or inference_resolution % 14
        ):
            raise ValueError("inference_resolution must be a positive multiple of 14")

        from .alignment import normalize_alignment_config

        alignment_options = normalize_alignment_config(alignment_options)

        if self.input_slice_dict[self.reference_sample_id]["feature"] != "img":
            adata_ref = sc.read_h5ad(
                f"{self.save_dir}/{sample_id_ref}/processed_data.h5ad"
            )

            adata_ref_raw = sc.read_h5ad(
                self.input_slice_dict[sample_id_ref]["raw_data_path"]
            )
            adata_save = sc.AnnData(
                X=adata_ref_raw.X,
                var=adata_ref_raw.var,
                obs=adata_ref.obs,
                obsm=adata_ref.obsm,
                uns=adata_ref.uns,
            )

            adata_save.obsm["aligned_spatial"] = adata_ref.obs[
                ["my_pixel_x", "my_pixel_y"]
            ].values

            ref_adata_save_path = (
                f"{self.save_dir}/alignment_output/{sample_id_ref}.h5ad"
            )
            adata_save.write(ref_adata_save_path)
            print(f"aligned {sample_id_ref} adata is saved to: {ref_adata_save_path}")
        else:
            ref_img_path = f"{self.save_dir}/{sample_id_ref}/RGB.png"
            ref_img = cv2.imread(ref_img_path)
            if ref_img is None:
                ref_img = Image.open(ref_img_path).convert("RGB")
                ref_img = np.array(ref_img)
                ref_img = cv2.cvtColor(ref_img, cv2.COLOR_RGB2BGR)
            ref_save_path = f"{self.save_dir}/alignment_output/{sample_id_ref}.png"
            cv2.imencode(".png", ref_img)[1].tofile(ref_save_path)
            print(f"{sample_id_ref} image saved to: {ref_save_path}")

        for pair_index, sample_id_src in enumerate(sample_id_src_list):
            image_path1 = f"{self.save_dir}/{sample_id_ref}/RGB.png"
            image_path2 = f"{self.save_dir}/{sample_id_src}/RGB.png"

            image0, image1 = self.load_images(image_path1, image_path2)

            print(
                f"****************** aligning {sample_id_src} to {sample_id_ref} ..... ******************"
            )
            from .alignment import ImageExpert, align_pair

            seed_inference(seed)
            coarse_expert = ImageExpert(
                coarse_weights_path,
                coarse_dinov2_path,
                inference_resolution,
                config=alignment_options,
            )
            fine_expert = ImageExpert(
                fine_weights_path,
                fine_dinov2_path,
                inference_resolution,
                config=alignment_options,
            )
            pair_options = dict(alignment_options)
            pair_options["pair_id"] = f"{sample_id_src}--to--{sample_id_ref}"
            artifact_dir = (
                Path(self.save_dir) / "alignment_diagnostics" / pair_options["pair_id"]
            )
            record = align_pair(
                coarse_expert,
                fine_expert,
                image0,
                image1,
                seed,
                pair_index,
                pair_options,
                artifact_dir,
            )
            artifact_dir.mkdir(parents=True, exist_ok=True)
            (artifact_dir / "alignment.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            M = np.asarray(record["coarse_matrix"])
            M_fine = np.asarray(record["fine_matrix"])
            T_total = np.asarray(record["matrix"])
            h, w = image0.shape[:2]
            image1_aligned = cv2.warpAffine(image1, M, (w, h), borderValue=(0, 0, 0))
            image1_final = cv2.warpAffine(
                image1_aligned, M_fine, (w, h), borderValue=(0, 0, 0)
            )
            image1_final_vis = image1_final.astype(np.float32) / 255.0
            image1_final_vis[(image1_final == 0).all(axis=-1)] = 1.0
            if visualize_correspondences:
                show_affine_inliers(image0, image1, image1_aligned, record)

            if self.input_slice_dict[sample_id_src]["feature"] != "img":
                adata_src = sc.read_h5ad(
                    f"{self.save_dir}/{sample_id_src}/processed_data.h5ad"
                )
                points_original = adata_src.obs[
                    ["my_pixel_x", "my_pixel_y"]
                ].values.astype(np.float32)
                points_homogeneous = np.hstack(
                    [
                        points_original,
                        np.ones((points_original.shape[0], 1), dtype=np.float32),
                    ]
                )
                points_final = np.dot(points_homogeneous, T_total.T)

                adata_src_raw = sc.read_h5ad(
                    self.input_slice_dict[sample_id_src]["raw_data_path"]
                )
                adata_save = sc.AnnData(
                    X=adata_src_raw.X,
                    var=adata_src_raw.var,
                    obs=adata_src.obs,
                    obsm=adata_src.obsm,
                    uns=adata_src.uns,
                )

                adata_save.obsm["aligned_spatial"] = points_final.copy()
                src_adata_save_path = (
                    f"{self.save_dir}/alignment_output/{sample_id_src}.h5ad"
                )
                adata_save.write(src_adata_save_path)
                print(
                    f"aligned {sample_id_src} adata is saved to: {src_adata_save_path}"
                )
            else:
                src_img_path = f"{self.save_dir}/{sample_id_src}/RGB.png"
                src_img = cv2.imread(src_img_path)
                if src_img is None:
                    src_img = Image.open(src_img_path).convert("RGB")
                    src_img = np.array(src_img)
                    src_img = cv2.cvtColor(src_img, cv2.COLOR_RGB2BGR)

                ref_h, ref_w = image0.shape[:2]
                src_img_aligned = cv2.warpAffine(
                    src=src_img,
                    M=T_total,
                    dsize=(ref_w, ref_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )

                src_save_path = f"{self.save_dir}/alignment_output/{sample_id_src}.png"
                cv2.imencode(".png", src_img_aligned)[1].tofile(src_save_path)
                print(f"aligned {sample_id_src} image is saved to: {src_save_path}")

            print(f"fine alignment done!")

            image0_vis = image0
            image1_vis = image1
            image1_aligned_vis = image1_aligned.astype(np.float32) / 255.0
            mask = (image1_aligned_vis == [0, 0, 0]).all(axis=-1)
            image1_aligned_vis[mask] = [1, 1, 1]
            if visualize_correspondences == True:
                plt.figure(figsize=(24, 6))

                plt.subplot(152)
                plt.imshow(image1_vis)
                plt.title("Original Src", fontsize=12)
                plt.axis("off")

                plt.subplot(151)
                plt.imshow(image0_vis)
                plt.title("Reference", fontsize=12)
                plt.axis("off")

                plt.subplot(153)
                plt.imshow(image1_aligned_vis)
                plt.title("Coarse Alignment", fontsize=12)
                plt.axis("off")

                plt.subplot(154)
                plt.imshow(image1_final_vis)
                plt.title("Fine Alignment (Final)", fontsize=12)
                plt.axis("off")

                plt.subplot(155)
                overlay = cv2.addWeighted(
                    image0_vis.astype(np.float32) / 255.0, 0.5, image1_final_vis, 0.5, 0
                )
                plt.imshow(overlay)
                plt.title("Overlay (Reference + Final Src)", fontsize=12)
                plt.axis("off")

                plt.tight_layout()
                plt.show()

            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            random.seed(42)
            np.random.seed(42)
            cv2.setRNGSeed(42)
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(42)
                torch.cuda.manual_seed_all(42)
            plt.close("all")

    def read_aligned_data(self, sample_id):
        if self.input_slice_dict[sample_id]["feature"] == "img":
            img_path = f"{self.save_dir}/alignment_output/{sample_id}.png"
            if not os.path.exists(img_path):
                raise FileNotFoundError(
                    f"Aligned image file not found for sample {sample_id} at path: {img_path}"
                )

            img = cv2.imread(img_path)
            if img is None:
                from PIL import Image

                img = Image.open(img_path).convert("RGB")
                img = np.array(img)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        else:
            data_path = f"{self.save_dir}/alignment_output/{sample_id}.h5ad"
            if not os.path.exists(data_path):
                raise ValueError("h5ad not exist!")
            return sc.read_h5ad(data_path)

    def visualize_aligned_slices(
        self,
        figsize=(4, 4),
        point_size=1,
        alpha_adata=0.7,
        alpha_img=0.9,
        color_map=None,
        save_fig=False,
        dpi=300,
    ):

        if color_map is None:
            default_colors = [
                "steelblue",
                "lightcoral",
                "forestgreen",
                "purple",
                "orange",
                "gold",
            ]
            sample_ids = list(self.input_slice_dict.keys())
            color_map = {
                sid: default_colors[i % len(default_colors)]
                for i, sid in enumerate(sample_ids)
            }

        vis_dir = f"{self.save_dir}/alignment_output/"
        if not os.path.exists(vis_dir):
            os.makedirs(vis_dir)

        ref_id = self.reference_sample_id
        ref_data = self.read_aligned_data(ref_id)

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        ref_extent = None
        if isinstance(ref_data, np.ndarray):
            if len(ref_data.shape) == 2:
                ax.imshow(ref_data, cmap="gray", alpha=alpha_img, zorder=1)
            else:
                ax.imshow(ref_data, alpha=alpha_img, zorder=1)

            ref_height, ref_width = ref_data.shape[:2]
            ref_extent = (0, ref_width, 0, ref_height)

            ax.set_xlim(0, ref_width)
            ax.set_ylim(0, ref_height)

        elif isinstance(ref_data, sc.AnnData):
            ref_coords = ref_data.obsm["aligned_spatial"]
            ax.scatter(
                ref_coords[:, 0],
                ref_coords[:, 1],
                s=point_size,
                color="gray",
                alpha=alpha_adata * 0.6,
                zorder=2,
                label=f"Reference: {ref_id}",
            )

            ref_x_min, ref_y_min = ref_coords.min(axis=0)
            ref_x_max, ref_y_max = ref_coords.max(axis=0)
            ref_extent = (ref_x_min, ref_x_max, ref_y_min, ref_y_max)

            ax.set_xlim(ref_x_min, ref_x_max)
            ax.set_ylim(ref_y_min, ref_y_max)

        for sample_id in self.input_slice_dict.keys():
            if sample_id == ref_id:
                continue

            print(f"Overlaying aligned slice for sample: {sample_id}")
            data = self.read_aligned_data(sample_id)

            if isinstance(data, np.ndarray):
                if ref_extent is None:
                    raise ValueError(
                        "Reference extent not defined - cannot align target image"
                    )

                if len(data.shape) == 2:
                    ax.imshow(
                        data,
                        cmap="gray",
                        alpha=alpha_img * 0.7,
                        extent=ref_extent,
                        zorder=3,
                    )
                else:  # RGB/RGBA
                    ax.imshow(data, alpha=alpha_img * 0.7, extent=ref_extent, zorder=3)

            elif isinstance(data, sc.AnnData):
                coords = data.obsm["aligned_spatial"]
                ax.scatter(
                    coords[:, 0],
                    coords[:, 1],
                    s=point_size,
                    color=color_map[sample_id],
                    alpha=alpha_adata,
                    zorder=4,
                    label=f"Sample: {sample_id}",
                )

        ax.invert_yaxis()

        ax.set_title(f"Aligned Slices (Reference: {ref_id})", fontsize=12, pad=10)
        ax.set_xlabel("X Coordinate (aligned)", fontsize=10)
        ax.set_ylabel("Y Coordinate (aligned)", fontsize=10)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_aspect("equal", adjustable="box")
        ax.legend(
            loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8, framealpha=0.9
        )
        plt.subplots_adjust(right=0.85)

        plt.tight_layout()
        if save_fig:
            save_path = f"{vis_dir}/aligned_slices_visualization.png"
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
            print(f"Combined visualization saved to: {save_path}")

        plt.show()

        plt.close(fig)
        del fig, ax

    def SpaMOMA_translate(
        self,
        adata_target,
        adata_src,
        save_path=None,
        k_neighbors=5,
        overlap_distance_threshold=20,
    ):
        if save_path is None:
            raise ValueError("Parameter save_path cannot be empty!")

        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        adata_translated = translator.translate(
            adata_target.copy(),
            adata_src.copy(),
            k_neighbors,
            overlap_distance_threshold,
        )
        adata_translated.write(save_path)

        return adata_translated

    def SpaMOMA_clustering(
        self,
        adata1,
        modality1,
        adata2,
        modality2,
        data_type,
        n_domains,
        method_list,
        cluster_types,
        add_key="consensus_clusters",
    ):

        if (
            {modality1, modality2} != {"rna", "peak"}
            and {modality1, modality2} != {"rna", "protein"}
            and {modality1, modality2} != {"gene_activity_score", "peak"}
            and {modality1, modality2} != {"gene_activity_score", "protein"}
        ):
            raise ValueError(
                f"Unsupported modality combination: {modality1} + {modality2}"
            )

        adata_final = adata1.copy()
        if "SpatialGlue" in method_list:
            from .downstream_function.clustering.run_SpatialGlue import run_SpatialGlue

            if data_type not in [
                "10x",
                "Stereo-CITE-seq",
                "Spatial-epigenome-transcriptome",
                "SPOTS",
            ]:
                raise ValueError(f"Unsupported data type for SpatialGlue: {data_type}")

            adata_final.obsm["SpatialGlue_emb"] = run_SpatialGlue(
                adata1.copy(), modality1, adata2.copy(), modality2, data_type
            )
        if "MISO" in method_list:
            from .downstream_function.clustering.run_MISO import run_MISO

            adata_final.obsm["MISO_emb"] = run_MISO(
                adata1.copy(), modality1, adata2.copy(), modality2
            )
        if "PRESENT" in method_list:
            from .downstream_function.clustering.run_PRESENT import run_PRESENT

            adata_PRESENT = run_PRESENT(
                adata1.copy(), modality1, adata2.copy(), modality2
            )

            adata_PRESENT = adata_PRESENT[adata_final.obs_names, :]

            adata_final.obsm["PRESENT_emb"] = adata_PRESENT.obsm["embeddings"].copy()

        from .downstream_function.clustering.cluster_utils import (
            run_leiden,
            run_louvain,
            run_mclust,
        )

        cluster_cols = []
        for method in method_list:
            if "louvain" in cluster_types or "leiden" in cluster_types:
                sc.pp.neighbors(adata_final, use_rep=f"{method}_emb")

            if "leiden" in cluster_types:
                adata_final = run_leiden(
                    adata_final,
                    n_cluster=n_domains,
                    use_rep=f"{method}_emb",
                    key_added=f"{method}_leiden",
                )
                cluster_cols.append(f"{method}_leiden")

            if "louvain" in cluster_types:
                adata_final = run_louvain(
                    adata_final,
                    n_cluster=n_domains,
                    use_rep=f"{method}_emb",
                    key_added=f"{method}_louvain",
                )
                cluster_cols.append(f"{method}_louvain")
            if "mclust" in cluster_types:
                run_mclust(
                    adata_final,
                    key=f"{method}_emb",
                    add_key=f"{method}_mclust",
                    n_clusters=n_domains,
                    use_pca=True,
                )
                cluster_cols.append(f"{method}_mclust")

        for col in cluster_cols:
            adata_final.obs[col] = adata_final.obs[col].astype("float")
            nan_count = adata_final.obs[col].isna().sum()

            if nan_count > 0:
                adata_final.obs[col] = adata_final.obs[col].fillna(0)

            adata_final.obs[col] = adata_final.obs[col].astype(int)

        from .downstream_function.clustering.cluster_utils import (
            consensus_vote_from_existing,
        )

        adata_final = consensus_vote_from_existing(
            adata=adata_final,
            cluster_cols=cluster_cols,
            n_clusters=n_domains,
            add_key=add_key,
        )
        for col in cluster_cols:
            adata_final.obs[col] = adata_final.obs[col].astype(str)

        return adata_final

    def SpaMOMA_clustering_multiple_slices(
        self,
        multiple_slices_dict,
        reference_modality_dict,
        batch_key="batch",
        n_domains=10,
        spatial_key="aligned_spatial",
        add_key="integrative_clusters",
        overlap_distance_threshold=20,
        smooth=True,
        k_smooth=6,
        smooth_outlier_threshold=0.7,
    ):
        from .downstream_function.clustering.run_PRESENT import (
            run_PRESENT_multiple_slices,
        )
        from .downstream_function.clustering.cluster_utils import (
            domain_label_transfer,
            run_leiden,
            identify_overlapping_regions_multi_slices,
            spatial_neighborhood_voting,
        )

        if len(list(multiple_slices_dict.keys())) > 2:
            raise ValueError("Only two slices are supported for joint clustering.")

        multiple_slices_dict = identify_overlapping_regions_multi_slices(
            multiple_slices_dict,
            distance_threshold=overlap_distance_threshold,
            spatial_key=spatial_key,
        )

        adata_PRESENT = run_PRESENT_multiple_slices(
            multiple_slices_dict, batch_key, spatial_key
        )
        sc.pp.neighbors(adata_PRESENT, use_rep=f"PRESENT_emb")
        adata_PRESENT = run_leiden(
            adata_PRESENT, n_cluster=n_domains, use_rep="PRESENT_emb", key_added=add_key
        )

        labeled_full_adata_dict = {}

        for sample_id, transfer_reference_omics in reference_modality_dict.items():
            full_adata = multiple_slices_dict[sample_id][
                transfer_reference_omics
            ].copy()
            full_adata_with_label = domain_label_transfer(
                batch_id=sample_id,
                full_adata=full_adata,
                joint_cluster_adata=adata_PRESENT,
                domain_key=add_key,
                seed=0,
                batch_key=batch_key,
            )
            if smooth == True:
                full_adata_with_label = spatial_neighborhood_voting(
                    full_adata_with_label,
                    cluster_col=add_key,
                    spatial_key=spatial_key,
                    k=k_smooth,
                    outlier_threshold=smooth_outlier_threshold,
                    new_cluster_col=f"{add_key}_smoothed",
                )

            labeled_full_adata_dict[sample_id] = full_adata_with_label

        return labeled_full_adata_dict

    def SpaMOMA_enhance_resolution(
        self, img_path, adata, pseudo_spot_size=10, weight_decay=4, n_neighbors=4
    ):
        from .downstream_function.resolution_enhancement.enhance_resolution import (
            enhance_resolution,
        )

        enhanced_adata = enhance_resolution(
            adata, img_path, pseudo_spot_size, weight_decay, n_neighbors
        )
        return enhanced_adata
