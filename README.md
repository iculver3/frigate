<p align="center">
  <img align="center" alt="logo" src="docs/static/img/branding/frigate.png">
</p>

# Frigate NVR™ - Realtime Object Detection for IP Cameras

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/language-badge.svg" alt="Translation status" />
</a>

\[English\] | [简体中文](https://github.com/blakeblackshear/frigate/blob/dev/README_CN.md)

A complete and local NVR designed for [Home Assistant](https://www.home-assistant.io) with AI object detection. Uses OpenCV and Tensorflow to perform realtime object detection locally for IP cameras.

Use of a GPU or AI accelerator is highly recommended. AI accelerators will outperform even the best CPUs with very little overhead. See Frigate's supported [object detectors](https://docs.frigate.video/configuration/object_detectors/).

- Tight integration with Home Assistant via a [custom component](https://github.com/blakeblackshear/frigate-hass-integration)
- Designed to minimize resource use and maximize performance by only looking for objects when and where it is necessary
- Leverages multiprocessing heavily with an emphasis on realtime over processing every frame
- Uses a very low overhead motion detection to determine where to run object detection
- Object detection with TensorFlow runs in separate processes for maximum FPS
- Communicates over MQTT for easy integration into other systems
- Records video with retention settings based on detected objects
- 24/7 recording
- Re-streaming via RTSP to reduce the number of connections to your camera
- WebRTC & MSE support for low-latency live view

## Documentation

View the documentation at https://docs.frigate.video

## Local build and verification

### Build the Docker image

Install Docker with Buildx and GNU Make. On macOS, start Docker Desktop first. Run these commands from the repository root:

```bash
docker info
make local
docker image inspect frigate:latest --format 'ID={{.Id}} Size={{.Size}}'
```

`make local` builds and loads `frigate:latest` for the Docker engine's architecture, including the Python backend and production web frontend. It generates ignored build metadata in `frigate/version.py` and `web/.env`; it does not start the application.

If Docker is unavailable, start the engine before building. If the build fails during image export with an `EOF` or connection error, check the engine's status. On Docker Desktop, restart it with `docker desktop restart`, confirm `docker info` succeeds, then retry `make local`.

### Run an isolated smoke test

Use the same terminal for setup and cleanup so that `FRIGATE_VERIFY_DIR` remains available. Create a temporary configuration without modifying the project's `config/` directory:

```bash
FRIGATE_VERIFY_DIR=$(mktemp -d /tmp/frigate-verify.XXXXXX)
cat > "$FRIGATE_VERIFY_DIR/config.yml" <<'YAML'
mqtt:
  enabled: false
auth:
  enabled: false
tls:
  enabled: false
cameras: {}
YAML

docker run -d \
  --name frigate-verify \
  --shm-size=256m \
  -p 127.0.0.1:8971:8971 \
  --mount "type=bind,source=$FRIGATE_VERIFY_DIR,target=/config" \
  --mount type=tmpfs,destination=/tmp/cache,tmpfs-size=536870912 \
  frigate:latest
```

Authentication and TLS are disabled only for this local smoke test. Keep the port bound to `127.0.0.1`; do not use this configuration for deployment. Port 5000 is not published, avoiding conflicts with services such as macOS AirPlay Receiver.

Check startup logs and repeat the status command until health is `healthy`. If the container exits or becomes unhealthy, inspect its logs before proceeding:

```bash
docker logs --tail 100 frigate-verify
docker inspect frigate-verify \
  --format 'Status={{.State.Status}} Health={{.State.Health.Status}} Restarts={{.RestartCount}}'
```

Expect `Status=running Health=healthy Restarts=0`. Verify that the web UI and API endpoints return HTTP 200:

```bash
curl --fail --silent --show-error -o /dev/null \
  -w 'Web UI HTTP %{http_code}\n' http://127.0.0.1:8971/
curl --fail --silent --show-error http://127.0.0.1:8971/api/
curl --fail --silent --show-error http://127.0.0.1:8971/api/version
curl --fail --silent --show-error http://127.0.0.1:8971/api/stats
```

The health endpoint should report `Frigate is running. Alive and healthy!`, the version should match the build, and stats should contain an empty `cameras` object. Open http://127.0.0.1:8971 to check UI rendering and confirm JavaScript and CSS requests succeed in the browser's network panel.

This smoke test verifies startup and HTTP serving, not camera streaming, object detection, MQTT integration, or recording. A CPU detector warning is expected with the default test configuration.

### Clean up

Stop and remove the test container before deleting its temporary configuration and database:

```bash
docker stop frigate-verify && docker rm frigate-verify
```

After the container has been removed, delete the temporary directory:

```bash
case "${FRIGATE_VERIFY_DIR:-}" in
  /tmp/frigate-verify.*)
    rm -r -- "${FRIGATE_VERIFY_DIR:?}"
    unset FRIGATE_VERIFY_DIR
    ;;
esac
```

The `frigate:latest` image remains available for future use.

## GPU deployment: uploaded video analysis

The upload worker runs object detection and person pose estimation on an NVIDIA GPU without requiring a live camera. **Object detection is operational; fall assessment is experimental, and slip classification is unavailable.** The verified deployment on `192.168.2.144` uses container `frigatecam-gpu`, image `frigatecam:gpu-activity-4271c7800-1`, and GPU 1 (RTX PRO 6000 Blackwell Max-Q). Do not reuse the unauthenticated local smoke-test configuration above.

### Build on the GPU server

Use an amd64 Linux host with Docker Buildx, GNU Make, a working NVIDIA driver, and NVIDIA Container Toolkit with CDI support. Run `nvidia-ctk cdi list` and select **one** device. The current host has a dedicated CDI entry for GPU 1; `onnx:0` in the config below refers to that card's index **inside** the container, not host GPU 0.

Stage the feature source in a private build directory, preserving file modes. The verified build includes uncommitted backend, frontend, and Nginx changes on top of `4271c7800`: `git archive HEAD` alone will silently build the old UI. Include the reviewed modified and new source files, not local credentials, uploaded clips, or model weights. From the staged repository root on the server:

```bash
BUILD_ID="4271c7800-activity-$(date -u +%Y%m%d%H%M%S)"
IMAGE="frigatecam:gpu-$BUILD_ID"
make version COMMIT_HASH="$BUILD_ID" GITHUB_REF_NAME=dev
ARCH=amd64 COMPUTE_LEVEL="50 60 70 80 90" \
  docker buildx bake --file=docker/tensorrt/trt.hcl tensorrt \
  --set "tensorrt.tags=$IMAGE" --load
```

### Stage models and configure Frigate

The worker does not download models. Under `$HOME/frigatecam-builds/activity-models` on the server, place the [YOLOX-tiny ONNX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx), its [80 COCO class names in upstream order](https://github.com/Megvii-BaseDetection/YOLOX/blob/0.1.1rc0/yolox/data/datasets/coco_classes.py) as `yolox-coco80.txt` (one `index  label` per line, starting at `0  person`), and the `rtmo-s.onnx` artifact pinned in the [pose model manifest](frigate/data_processing/common/fall_detection/pose_model.json). Keep the model licenses with the files. The container's runtime user needs read access.

Verify the staged files before starting the service:

```bash
MODEL_DIR="$HOME/frigatecam-builds/activity-models"
(cd "$MODEL_DIR" && sha256sum --check <<'SUMS'
427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7  yolox_tiny.onnx
0a46b4e03398728430273e2e9a19171d8de21280a20a9a3b2c6ffc8709dc4228  yolox-coco80.txt
1cd6a3517658903233e9ccb78666554862f57f0944b6886e2048093594aef4e7  rtmo-s.onnx
SUMS
)
```

Merge these settings into `/config/config.yml`, preserving existing accounts, cameras, and unrelated settings. For an upload-only installation, `cameras: {}` and `mqtt: {enabled: false}` are sufficient alongside this fragment. The ONNX detector needs the `.onnx` file, **not** the bundled OpenVINO `.xml` model.

```yaml
auth:
  enabled: true
tls:
  enabled: true
models:
  - scene: default
    devices: ["onnx:0"]
    path: /activity-models/yolox_tiny.onnx
    labelmap_path: /activity-models/yolox-coco80.txt
    model_type: yolox
    width: 416
    height: 416
    input_tensor: nchw
    input_pixel_format: bgr
    input_dtype: float_denorm
fall_detection:
  pose_model_path: /activity-models/rtmo-s.onnx
  device: GPU
```

### Start or upgrade

For upgrades, first test the candidate image with separate config/media storage and a spare loopback port. Back up the production config **before** editing it. At cutover, stop and rename the old container to keep it for rollback; never run two instances against the same writable volumes. Use the existing volume names below to preserve accounts and recordings. With `IMAGE` and `MODEL_DIR` set as above, the production launch is:

```bash
GPU_DEVICE=nvidia.com/frigate=GPU-417dfd95-e4cd-6b87-c9bd-5d0c6514eb74
docker run -d --name frigatecam-gpu --restart=unless-stopped \
  --device="$GPU_DEVICE" --shm-size=256m --tmpfs /tmp/cache:rw,size=512m \
  --log-driver=json-file --log-opt max-size=10m --log-opt max-file=3 \
  -p 127.0.0.1:8971:8971 \
  --mount type=volume,src=frigatecam-gpu-config,dst=/config \
  --mount type=volume,src=frigatecam-gpu-media,dst=/media/frigate \
  --mount "type=bind,src=$MODEL_DIR,dst=/activity-models,readonly" \
  "$IMAGE"
docker inspect frigatecam-gpu --format 'Health={{.State.Health.Status}} Restarts={{.RestartCount}}'
```

Wait for `healthy` with no restart loop. Keep port 5000 unpublished. If cutover fails, stop and rename the replacement, restore the previous config, then rename and start the retained container. For the verified cutover these backups are `frigatecam-gpu-pre-activity1` and `/config/.config-pre-activity1.yml`; neither rollback nor upgrade requires deleting the volumes.

### Verify through the browser

From your workstation, forward the authenticated HTTPS port over SSH (substitute your SSH user or host alias):

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18971:127.0.0.1:8971 user@192.168.2.144
```

Open [Analyze a video clip](https://127.0.0.1:18971/activity-analysis), sign in as a named administrator, choose a local MP4, and select **Upload and analyze**. Wait for **Analysis complete** and inspect **Detected objects** and **Activity assessments**. Anonymous access to `/api/activity-analysis/jobs/...` on the HTTPS port should return `401`.

To repeat the browser check, generate a three-second control clip from the repository's public example image on a workstation with FFmpeg, then upload the resulting file:

```bash
ffmpeg -n -loop 1 -i docs/static/img/plus/attribute-example-face.jpg \
  -t 3 -vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' -r 5 -c:v libx264 \
  -pix_fmt yuv420p /tmp/frigate-people-and-cars.mp4
```

The verified UI run checked **15 frames**, returned **15 person detections** (peak confidence 0.91) and **30 car detections** (0.89), and analyzed **13 confirmed-person samples**, skipping none. Counts are detections across sampled frames, not unique people or vehicles. This still-image clip tests the upload-to-results path, not motion recognition.

### Current limitations

- **Input and capacity:** One active upload or analysis job. MP4 with one H.264 video stream only, up to 250 MiB, 10 minutes, 1080p (landscape or portrait), and 60 input FPS. The worker samples up to 5 FPS and yields to busy live detectors. Very brief actions can fall between samples.
- **Falls:** Only confirmed person tracks supply pose evidence. Occlusion, overlapping people, or track loss can leave too little evidence. Any timestamped fall candidate is for manual review; its score is not a calibrated probability. The UI reports **Classifier not validated**. Accuracy on representative labeled camera footage has not been established.
- **Slips:** No separately validated slip model is installed. **Classifier unavailable** does not mean “no slip,” and a possible fall does not establish its cause.
- **Privacy and retention:** Analysis stays local. Uploaded clips do not create live events or alerts and are not used for training. Raw files are removed after completion, failure, or cancellation. Results can be deleted immediately and otherwise expire after 24 hours or on service restart.

### Train and evaluate upload classifiers offline

Use a separate research directory, not the upload or recording volumes. Manually annotate event intervals and people in footage licensed for training and the intended use of the weights. Include slips with recovery, slips ending in falls, trips, non-slip falls, and ordinary activity. Split by person, camera, and session, not by frame. Freeze the split and acceptance targets before fitting. Clip-level descriptions and person boxes alone do not identify when a slip occurred.

From the repository root, use these commands to get the input formats:

```bash
MOD=frigate.data_processing.common.fall_detection
python3 -m "$MOD.trace_extraction" --schema
python3 -m "$MOD.slip_evaluation" --schema split
python3 -m "$MOD.slip_training" --schema
python3 -m "$MOD.fall_evaluation" --schema manifest
```

In the Frigate environment, extract traces for each research MP4 using its digest and the pinned models from the deployment instructions. Review the track fragments against annotations before assigning `person_id`; unmatched tracks are not training examples. Supply the reviewed associations in the entry and re-run into a new directory. Record the emitted trace hashes in the split inventory.

```bash
python3 -m "$MOD.trace_extraction" --entry "$ENTRY" --models "$MODEL_DIR" --device 0 --output "$NEW_TRACE_DIR"
```

The offline trainer requires Python 3.13, NumPy, Pydantic 2, scikit-learn 1.7 or newer, ONNX, and ONNX Runtime. It uses the training traces to fit a temporal network and the tuning traces to select its checkpoint and thresholds. The recipe pins the split file's SHA-256 and records source rights, attribution, and the weights license. The output directory must not already exist.

```bash
python3 -m "$MOD.slip_training" --split "$SPLIT" --recipe "$RECIPE" --output "$CANDIDATE"
python3 -m "$MOD.slip_evaluation" --split "$SPLIT" --model "$CANDIDATE/model.json" --device 0
python3 -m "$MOD.fall_evaluation" --manifest "$FALL_SPLIT" --manifest-sha256 "$FROZEN_FALL_SPLIT_SHA256"
```

The trainer writes `slip-coco17-v1.onnx`, `checkpoint.npz`, `model.json`, `recipe.json`, and `training.json`. Export checks compare tuning-window scores against the checkpoint. This is not an accuracy test: review the held-out reports and GPU behavior independently. Training and evaluation never approve a model or turn on live alerts.

When a licensed source provides only **clip-level labels**, use the separate development trainers. They fit from the observed windows of each clip without assigning a label or a ground-truth onset to each frame. Register trace hashes, actual usage rights, and source groups before fitting. For slip training, identify camera, projected motion-capture, and simulated inputs separately. The latter two are fit-only and never establish camera performance.

```bash
python3 -m "$MOD.slip_candidate" --schema
python3 -m "$MOD.slip_candidate" --inventory "$DEV_INVENTORY" --sha256 "$DEV_SHA256" --frames 3 --output "$NEW_SLIP_DIR"
python3 -m "$MOD.fall_candidate" --schema
python3 -m "$MOD.fall_candidate" --fit "$FALL_RECIPE" --sha256 "$RECIPE_SHA256" --output "$NEW_FALL_WEIGHTS"
```

The slip bundle includes `slip-motion-bag-v1.onnx`, its runtime manifest, a NumPy checkpoint, the development inventory with attribution, and per-clip coverage and scores. The fall checkpoint is JSON with learned coefficients and digests for its feature implementation and recipe. Neither development artifact is automatically loaded into the upload worker. Before approval, evaluate the frozen artifacts on unseen, representative camera footage with independently timed events and continuous background exposure. A development clip flag, an unobserved person, or a simulated recovery is not an event-level validation result.

## Donations

If you would like to make a donation to support development, please use [Github Sponsors](https://github.com/sponsors/blakeblackshear).

## License

This project is licensed under the **MIT License**.

- **Code:** The source code, configuration files, and documentation in this repository are available under the [MIT License](LICENSE). You are free to use, modify, and distribute the code as long as you include the original copyright notice.
- **Trademarks:** The "Frigate" name, the "Frigate NVR" brand, and the Frigate logo are **trademarks of Frigate, Inc.** and are **not** covered by the MIT License.

Please see our [Trademark Policy](TRADEMARK.md) for details on acceptable use of our brand assets.

## Screenshots

### Live dashboard

<div>
<img width="800" alt="Live dashboard" src="https://github.com/blakeblackshear/frigate/assets/569905/5e713cb9-9db5-41dc-947a-6937c3bc376e">
</div>

### Streamlined review workflow

<div>
<img width="800" alt="Streamlined review workflow" src="https://github.com/blakeblackshear/frigate/assets/569905/6fed96e8-3b18-40e5-9ddc-31e6f3c9f2ff">
</div>

### Multi-camera scrubbing

<div>
<img width="800" alt="Multi-camera scrubbing" src="https://github.com/blakeblackshear/frigate/assets/569905/d6788a15-0eeb-4427-a8d4-80b93cae3d74">
</div>

### Built-in mask and zone editor

<div>
<img width="800" alt="Built-in mask and zone editor" src="https://github.com/blakeblackshear/frigate/assets/569905/d7885fc3-bfe6-452f-b7d0-d957cb3e31f5">
</div>

## Translations

We use [Weblate](https://hosted.weblate.org/projects/frigate-nvr/) to support language translations. Contributions are always welcome.

<a href="https://hosted.weblate.org/engage/frigate-nvr/">
<img src="https://hosted.weblate.org/widget/frigate-nvr/multi-auto.svg" alt="Translation status" />
</a>

---

**Copyright © 2026 Frigate, Inc.**
