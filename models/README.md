# Models

This folder contains local model artifacts for training and inference.

Application inference defaults:

- `perch_detector_yolo11n_best.pt`: trained YOLO perch detector.
- `eagle_count_resnet18_auto_roi.pkl`: fastai ROI 4-class eagle count classifier.

Current classifier labels:

- `na`
- `no_eagle`
- `one_eagle`
- `two_eagles`

Other files in this folder may be base checkpoints or older experimental exports.

Model binaries are ignored by Git. Back this folder up outside the repository after retraining or refreshing models.
