# Third-party code

## Ultralytics YOLOv5 v7.0.0

`third_party/yolov5/` is a **pruned, unmodified** copy of the official
[ultralytics/yolov5](https://github.com/ultralytics/yolov5) repository,
version 7.0.0 (tag `v7.0`), as contained in the original state of this
repository (commit `3ed4f0fa9f500303cd0306df8943781fb96d361e`).

Kept for training / validation / inference:

```
train.py  val.py  detect.py
models/           utils/           data/hyps/
requirements.txt  LICENSE
```

Removed because this project never uses them: `classify/`, `segment/`,
`export.py`, `hubconf.py`, `data/*.yaml`, `data/images/`, `data/scripts/`,
`.github/`, docs and tutorial notebooks.

YOLOv5 is distributed under the GNU General Public License v3.0; see
`third_party/yolov5/LICENSE`. It is invoked as a subprocess with
`cwd=third_party/yolov5`, so its `utils`/`models` packages never shadow the
project's own modules. No file inside `third_party/yolov5/` is edited by this
project; every project-specific setting is passed on the command line from
`configs/default.yaml` (see `detect/train_yolo.py`).

## HRSC-2016

The dataset is **not** redistributed here. Download the official release
(HUST / Image Recognition and Artificial Intelligence Laboratory) and point
`paths.dataset_root` at it; `data/prepare_hrsc.py` only reads it.
