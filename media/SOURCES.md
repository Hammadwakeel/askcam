# Media and data sources

Raw inputs are **not** committed. `media/demo.mp4` and `media/demo.gif` are screen recordings of the
AskCam web UI while the app ran on a Jetson Orin Nano; the camera picture inside the UI is the demo feed
described below (a modified work: resized, re-timed and joined).

## Demo camera feed (Pexels License)

| Part | Source | Creator | Used |
|---|---|---|---|
| 1 | https://www.pexels.com/video/people-crossing-the-street-5631418/ (file `5631418-hd_1280_720_25fps.mp4`) | Pexels contributor (see page) | full clip, 37.4 s, city intersection at dusk |
| 2 | https://www.pexels.com/video/people-walking-around-a-shopping-mall-20597684/ (file `20597684-hd_1920_1080_30fps.mp4`) | Engin Akyurt | first 45 s, mall atrium |

The two clips are joined into one 1280x720, 25 fps, 82.4 s file (`media_in/camera.mp4`) to emulate a
PTZ camera touring two presets (this also exercises the scene-change keyframe sampler). Rebuild with
`askcam fetch --demo-feed media_in/camera.mp4` (OpenCV) or with ffmpeg:

```
ffmpeg -i 5631418-hd_1280_720_25fps.mp4 -i 20597684-hd_1920_1080_30fps.mp4 -filter_complex \
 "[0:v]scale=1280:720,fps=25,setsar=1[a];[1:v]trim=0:45,setpts=PTS-STARTPTS,scale=1280:720,fps=25,setsar=1[b];[a][b]concat=n=2:v=1:a=0[v]" \
 -map "[v]" -c:v libx264 -crf 23 -pix_fmt yuv420p -an media_in/camera.mp4
```

Licence: [Pexels License](https://www.pexels.com/license/) - free to use and modify, attribution not
required (given here anyway); no sale of unaltered copies, no redistribution on stock platforms,
identifiable people must not be shown in a bad light, no implied endorsement. The people in both clips are
passers-by filmed from a distance; AskCam only describes and counts them.

## Evaluation data (downloaded by scripts, never committed)

| Data | Licence | Used for | Script |
|---|---|---|---|
| VQAv2 validation questions + annotations (https://visualqa.org/download.html) | CC BY 4.0 | 60-question subset in `bench/vqa_eval_60.json` (questions and the 10 human answers are redistributed under CC BY 4.0 with this attribution) | `bench/prepare_vqa.py` |
| COCO val2014 images (https://cocodataset.org) | Flickr images under their individual licences ([COCO terms](https://cocodataset.org/#termsofuse)) | the images for those 60 questions + 2 warm-up images, fetched by URL at eval time | `bench/prepare_vqa.py` |

VQAv2 citation: Y. Goyal, T. Khot, D. Summers-Stay, D. Batra, D. Parikh, "Making the V in VQA Matter:
Elevating the Role of Image Understanding in Visual Question Answering", CVPR 2017.

## Models (downloaded at run time, never committed)

| Model | Licence | Source |
|---|---|---|
| Qwen3-VL-2B-Instruct, Q4_K_M GGUF (`qwen3-vl:2b-instruct`) | Apache-2.0 | https://ollama.com/library/qwen3-vl , https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct |
| moondream2 (`moondream`, Ollama build of the 2024 release) | Apache-2.0 | https://ollama.com/library/moondream , https://huggingface.co/vikhyatk/moondream2 |
| Gemma 3 4B IT, Q4_K_M (`gemma3:4b`) | Gemma Terms of Use (use allowed, with the Gemma prohibited-use policy) | https://ollama.com/library/gemma3 , https://ai.google.dev/gemma/terms |
| all-MiniLM-L6-v2 (`all-minilm`) text embeddings | Apache-2.0 | https://ollama.com/library/all-minilm |
| YOLOX-tiny / YOLOX-s ONNX (COCO, 80 classes) | Apache-2.0 | https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 |
