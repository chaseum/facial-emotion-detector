# Video analysis security (draft to edit)

[Video mode](../src/infer_video.py) can save annotated frames with `--out` and a timeline with `--csv`. The CSV opens in write mode and can overwrite a previous run. Use fresh paths and keep recordings and predictions private.

Use synthetic frames for verification. The separate `cam` command accesses the webcam.
