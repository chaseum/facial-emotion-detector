---
name: verify
description: Run the local Video analysis smoke check and report what appeared.
---

# Verify Video analysis

1. From the repo root, use a fresh Python 3.10 environment with `python -m pip install numpy==1.23.5 opencv-python==4.10.0.84`. Run `python -m compileall -q run.py src`.
2. Use unused filenames. Make a synthetic clip with no camera or dataset.

```sh
python -c "import cv2,numpy as np; w=cv2.VideoWriter('sample.avi',cv2.VideoWriter_fourcc(*'MJPG'),10,(320,240)); assert w.isOpened(); [w.write(np.full((240,320,3),i*10,np.uint8)) for i in range(12)]; w.release()"
python run.py video --video sample.avi --csv sample.csv
```

3. Check for the five columns starting with `time_sec` and 12 data rows. Run `python run.py video --video missing.avi` with a nonexistent path. Expect a nonzero exit and Cannot open video.
4. Report the row count and error. This checks the video pipeline only. Leave training, face recognition and the webcam off.
