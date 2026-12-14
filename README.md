# Baku road-quality revision: code and data

Code and data for the IYRC revision of "Image-Based Road-Quality Classification with Deep Learning: An Ordinal Interpretation of StreetSurfaceVis Labels and a Screening Application in Baku, Azerbaijan".

## Contents
- `split_grouped.csv`: StreetSurfaceVis image IDs (`mapillary_image_id`), pseudonymous photographer group (`group_id`), split (`train`/`val`/`test`) and label (0 Good, 1 Intermediate, 2 Poor). Photographer identifiers have been replaced with anonymous group codes; the mapping is not published. Splits contain no group in more than one partition.
- `scripts/train_torch.py`: training and evaluation (PyTorch, road crop 10–90% width, 50–90% height).
- `scripts/train_grouped.py`: Keras variant of the same recipe (not used for final results).
- `scripts/ci_from_predictions.py`: confidence intervals from per-image predictions.
- `scripts/eval_baku_labels.py`: agreement between raters and the model on the 200-image Baku sample.
- `scripts/predict_baku.py`, `scripts/predict_baku_full.py`: Baku predictions.
- `scripts/make_grouped_split.py`: builds the split from the raw StreetSurfaceVis metadata (needs the original photographer IDs, which are not published).
- `baku_predictions_384.csv`: final predictions for the 829 scored Baku images.
- `label_sample/`: the 200-image labelling sheet.

## Data sources
- StreetSurfaceVis (Kapp et al., 2025), images from Mapillary. Images must be downloaded from Mapillary using their IDs; check Mapillary and StreetSurfaceVis licence terms before redistributing images.
- Baku images: Mapillary Graph API, Greater Baku bounding box.

## Privacy
Photographer IDs were replaced with pseudonymous group codes. Image IDs remain, and the original photographer can still be looked up through the Mapillary API from an image ID, so pseudonymisation reduces aggregation risk but does not make contributors anonymous.

## Licence
Data files (split file, labels, predictions) are released under CC BY-SA 4.0, consistent with the StreetSurfaceVis dataset and Mapillary imagery licence. Images are not redistributed here; download them from Mapillary by image ID. Code licence: to be decided by the authors.

Status: a permission query about publishing image IDs has been sent to Mapillary and is pending. If Mapillary objects, the image-ID columns will be removed in a new version.
