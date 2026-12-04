# HAR_NN — Human Action Recognition with Neural Networks

## Project layout
- `data/` — put the dataset here (see `data/README.md`)
- `notebooks/01_preprocessing.ipynb` — step 1: load, explore and preprocess the images
- `notebooks/02_har_efficientnet.ipynb` — model 1: EfficientNetB0 transfer learning in Keras (76.4% validation accuracy)
- `notebooks/03_har_clip_vit.ipynb` — **model 2 (final)**: fine-tuned CLIP ViT-B/16 in PyTorch, with near-duplicate-aware train/validation/test split and 5-fold cross-validation (Part 7)
- `notebooks/04_model_comparison_xai.ipynb` — teacher feedback: dropout 0.05, up to 25 epochs with early stopping (patience 3), 5 settings, weight decay 4e-4 vs 1e-3, 4 models compared, adjustment runs, clean curves and explainable AI
- `notebooks/05_clip_stable_training.ipynb` — CLIP ViT-B/16 retrained for smooth curves: weight averaging (EMA), layer-wise learning rates, weight decay 0.05, 25 epochs with early stopping, six settings
- `notebooks/06_model_selection.ipynb` — four models (two CLIP versions, ConvNeXt-Tiny, EfficientNet-B0) compared with the same curves, one chosen by a written rule
- `notebooks/07_clip_fit_search.ipynb` — ten CLIP ViT-B/16 variants (freezing, learning rate, dropout, drop path, strong augmentation, mixup/cutmix, stopping on validation loss, a combination) trained two at a time on Kaggle's two GPUs, to find curves with a small train–validation gap
- `notebooks/08_final_model.ipynb` — **final model**: CLIP ViT-B/16 variant J (8 of 12 blocks frozen, dropout 0.2, drop path 0.2, strong augmentation, mixup/cutmix), with learning curves, test results, explainable AI (occlusion maps, attention rollout), predictions on the unlabeled photos and 5-fold cross-validation
- `notebooks/09_convnext_fit_search.ipynb` — the same search for ConvNeXt-Tiny: twelve variants (freezing stages 1–4, learning rate, dropout, drop path, strong augmentation, mixup/cutmix, two combinations), chosen by the notebook 08 rule and compared with CLIP; saves validation and test predictions for the hybrid in notebook 10
- `notebooks/10_hybrid_clip_convnext.ipynb` — **the hybrid (novelty)**: CLIP ViT-B/16 (J) and ConvNeXt-Tiny (L) combined two ways, late fusion (weighted average of their predictions, weight chosen on validation) and a two-branch network that joins both networks' 768-number summaries in a new fusion layer (fusion layer only, or with the top layers); agreement analysis, the notebook 08 selection rule, per-class comparison with CLIP J and occlusion maps
- `notebooks/11_hybrid_clip_convnext_base.ipynb` — the hybrid with a **stronger partner**: notebook 10 showed ConvNeXt-Tiny was too weak (it fixed only 27 of CLIP J's 112 test mistakes), so CLIP J is paired with ConvNeXt-Base trained the CLIP way on LAION-2B (three versions, chosen by the rule); the fusion layer now starts from the two trained classifiers (the average of both networks' scores); late fusion, two hybrids, agreement analysis, the selection rule and occlusion maps, compared with notebook 10

## Dataset
[Human Action Recognition (HAR) Dataset on Kaggle](https://www.kaggle.com/datasets/meetnagadia/human-action-recognition-har-dataset) — 15 actions, ~12,600 labeled images.
Run the notebooks on Kaggle and attach this dataset with **Add Input**; no upload needed.

On Kaggle, turn on **GPU** and **Internet** (needed to download the pretrained weights) before **Run All**.

## Results
| Model | Accuracy |
|---|---|
| Random guessing (15 actions) | 6.7% |
| EfficientNetB0, transfer learning (notebook 02) | 76.4% (validation) |
| CLIP ViT-B/16, fine-tuned (notebook 03) | **92.2% (test: 1,151 of 1,249 photos)** |
| CLIP ViT-B/16, 5-fold cross-validation (notebook 03, Part 7) | **91.3% ± 0.6%** (folds 90.3–92.1%) |

Notebook 03 trained in 13 minutes on a Kaggle T4 GPU. Its test set is held out from training and model selection,
and near-duplicate photos are kept on one side of the split. The hardest action is texting (F1 0.85),
mostly confused with other phone actions such as listening to music and calling.
