# Video analysis design (draft to edit)

[run.py](../run.py) dispatches each command to a module in `src`. [Video analysis](../src/infer_video.py) combines motion and brightness changes, smooths the score and checks for cutscenes. With `--use_fer`, it also runs the face model during detected cutscenes.

Each CSV row records time, arousal, cutscene status, the face model label and its probability.
