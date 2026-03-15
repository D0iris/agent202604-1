# Embodied Data Demo

## Legacy Freeze And Runtime V2

The existing root-level runtime is now treated as `legacy`.
It remains runnable for comparison, but new runtime features must not be added to the old synchronous loop.

Freeze policy:

- legacy keeps runnable compatibility
- legacy only accepts fatal run-fix changes and shared-module extraction
- all new runtime architecture work goes to `runtime_v2/`
- reusable thin capabilities go to `shared/`
- offline relabeling and scoring go to `offline_pipeline/`

See:

- [docs/LEGACY_FREEZE.md](/Users/xxxiriea/Desktop/agent202604-1/docs/LEGACY_FREEZE.md)
- [docs/RUNTIME_V2_ARCHITECTURE.md](/Users/xxxiriea/Desktop/agent202604-1/docs/RUNTIME_V2_ARCHITECTURE.md)

## Runtime V2

`runtime_v2/` is the new asynchronous event-driven runtime for collection guidance.

Current canonical online path:

```text
camera/mic
-> raw recorder (video/audio)
-> detector_worker + hand_worker + asr_worker
-> task_rail_worker(rule engine + target tracker) + quality_worker
-> event_aggregator
-> guidance_manager
-> template feedback + low-frequency llm_responder
-> preview UI
```

Notes for future changes:

- the only current runtime entry is [runtime_v2/main.py](/Users/xxxiriea/Desktop/agent202604-1/runtime_v2/main.py)
- the current online preview UI is shared by `pick_cup`, `wash_dishes`, and `sweep_floor`
- the preview contract is:
  - left panel = current short step hint
  - right panel = recent template / LLM guidance
  - footer = `语音状态` and audio level bar
- do not replace the shared preview layout in [runtime_v2/preview/preview_window.py](/Users/xxxiriea/Desktop/agent202604-1/runtime_v2/preview/preview_window.py) unless the runtime UX contract is intentionally changed everywhere
- do not route the active online path back through the old monolithic [runtime_v2/perception/perception_worker.py](/Users/xxxiriea/Desktop/agent202604-1/runtime_v2/perception/perception_worker.py); that file is not the current main path

P0 currently supports:

- stable video/audio capture
- recorder-first raw persistence
- low-frequency perception
- rule-based missing-slot and quality checks
- event compression
- template feedback with debounce, cooldown, and TTL

P0 explicitly does not call any LLM.
P1 now adds an async event-level LLM path behind `llm_request_queue`, but it remains disabled by default in [configs/runtime_v2.yaml](/Users/xxxiriea/Desktop/agent202604-1/configs/runtime_v2.yaml).

Run the minimal demo with the included config:

```bash
./scripts/run_runtime_v2_demo.sh
```

Or directly:

```bash
./.venv/bin/python -m runtime_v2.main --config configs/runtime_v2.yaml
```

The default demo config uses:

- `dataset/sessions/session_0012/raw/video/cam_front.mp4`
- mock audio chunks
- timestamped mock transcripts from `configs/runtime_v2_mock_utterances.jsonl`

Run the async LLM mock demo:

```bash
./scripts/run_runtime_v2_llm_mock_demo.sh
```

Run the real async LLM demo with `.env`-backed `DEEPSEEK_API_KEY`:

```bash
./scripts/run_runtime_v2_llm_demo.sh
```

Run the offline annotation/scoring pipeline for one collected session:

```bash
./scripts/run_offline_annotation.sh dataset_v2/sessions/runtime_v2_0001
```

Run the v3 offline pipeline and export a new annotated review video:

```bash
./.venv/bin/python -m offline_pipeline_v3.runner \
  --session dataset_v2/sessions/runtime_v2_0001 \
  --config configs/offline_pipeline_v3.yaml \
  --export-annotated-video
```

This writes [annotated_video_v3.mp4](/Users/xxxiriea/Desktop/agent202604-1/dataset_v2/sessions/runtime_v2_0001/offline/annotated_video_v3.mp4) under the session `offline/` directory.

Export behavior:

- the exporter reads the original raw video frame by frame
- it writes every source frame back out without dropping frames
- the output video uses the source fps, so playback smoothness matches the original recording
- overlays come from offline v3 artifacts such as `target_tracks_v3.jsonl`, `hand_keypoints_v3.jsonl`, and `action_segments_v3.jsonl`
- if `ffmpeg` is available and the session has raw audio, the exporter muxes audio back into the annotated video

The offline pipeline now performs a raw-video replay pass and writes:

- `offline/manifest.json`
- `offline/frame_evidence.jsonl`
- `offline/object_tracks.jsonl`
- `offline/hand_tracks.jsonl`
- `offline/hand_keypoints.jsonl`
- `offline/hand_object_contact.jsonl`
- `offline/action_segments.jsonl`
- `offline/alignment.jsonl`
- `offline/thought_annotations.jsonl`
- `offline/task_phases.jsonl`
- `offline/subgoals.jsonl`
- `offline/quality_score.json`
- `offline/acceptance_report.json`

Runtime V2 now also writes `realtime/narration.jsonl` as an independent narration layer.
That keeps `language narration` separate from `events.jsonl` and gives the offline pipeline a stable input for:

- utterance alignment
- thought annotation
- task phase annotation
- subgoal annotation

## Runtime V2 Reason And Quality

`runtime_v2` now adds two recorder-safe real-time control paths:

- `reason/`: classify utterance intent as a structured `reason_type`
- `quality/`: sample frames for blur and camera readiness checks

The design goal is not heavier reasoning.
It is to reduce false `missing_reason` prompts and catch low-quality video early without blocking capture.

Reason detection order:

1. keyword rule match
2. async LLM classification only if the rule path fails
3. sliding window over the latest 3 utterances

Reason schema:

```json
{
  "reason_type": "goal|efficiency|correction|verification|preparation|none",
  "confidence": 0.0,
  "source": "rule|llm"
}
```

Example:

```json
{
  "utterance": "我是为了把杯子放稳一点，所以先重新调整位置。",
  "reason_type": "goal",
  "confidence": 0.92,
  "source": "rule"
}
```

Quality detection path:

- sampled from `quality_frame_queue`
- default quality sampling rate: `5 FPS`
- blur score: `var(Laplacian(gray_frame))`
- blur categories:
  - `sharp`: `> 120`
  - `acceptable`: `> 80`
  - `blurry`: `<= 80`

Realtime quality policy:

- a 2-second camera check runs at task start
- if blur stays high-risk, quality prompts take priority over reasoning prompts
- analysis frames may be dropped
- raw recording may not be dropped

Current camera check uses:

- blur score
- brightness
- hand visibility
- object visibility

Pass condition:

- continuous 2 seconds
- `blur_score > 80`
- `hand_visible == True`
- `object_visible == True`

If that fails, the runtime prompts:

`请调整相机位置或擦拭镜头。`

Blur feedback now uses:

- `画面有点模糊，请保持头部稳定。`
- `画面持续模糊，请暂停操作并稳定镜头。`

Run the real pick-cup collection path with:

```bash
./.venv/bin/python -m runtime_v2.main --config configs/runtime_v2_pick_cup_test.yaml
```

What to expect during the run:

- a Chinese preview window opens
- the footer shows `语音状态` and an audio level bar
- the right panel shows template or LLM guidance
- the left panel shows the current short step hint

Run the other complex-task collection paths with:

```bash
./.venv/bin/python -m runtime_v2.main --config configs/runtime_v2_wash_dishes.yaml
./.venv/bin/python -m runtime_v2.main --config configs/runtime_v2_sweep_floor.yaml
```

These tasks use the same shared preview implementation and the same recorder-first online control path.

## Runtime V2 Hand Layer

The online hand path is intentionally coarse.
Its job is collection control, not final supervision labels.

Current online behavior:

- [runtime_v2/perception/hand_worker.py](/Users/xxxiriea/Desktop/agent202604-1/runtime_v2/perception/hand_worker.py) only emits:
  - left/right hand visibility
  - any hand visible
  - whether a hand is near the current focus object
  - coarse `two_hand_state`
- [shared/vision.py](/Users/xxxiriea/Desktop/agent202604-1/shared/vision.py) uses MediaPipe when available
- if MediaPipe is available, `HandPose.keypoints_xy` is populated internally
- if MediaPipe is unavailable, the runtime falls back to a heuristic skin-mask hand detector, which has no joint keypoints

Why there is no dedicated real-time hand-joint control layer:

- the online runtime is a collection controller, not a full annotation stack
- the main online rules only need coarse signals for drift / visibility correction
- stable joint-level semantics would cost more CPU and create more false online triggers
- authoritative hand keypoints belong to the offline pass, which already writes `offline/hand_keypoints.jsonl`

So the current design is:

- online: coarse hand visibility and hand-near-focus control
- offline: detailed hand keypoint evidence for later analysis

Run offline scoring after the session:

```bash
LATEST_SESSION="$(ls -td dataset_v2/sessions/runtime_v2_pick_cup_* | head -n 1)"
./.venv/bin/python -m offline_pipeline.annotation_runner --session "$LATEST_SESSION" --config configs/offline_pipeline.yaml
```

Offline acceptance now includes blur hard rules:

- `blurry_ratio > 0.50` -> `review_major`
- `blurry_ratio > 0.65` -> `reject_rerecord`

Mac local stage-6 demo for embodied data collection and local review. The current system includes camera capture, YOLO11s-seg inference, ByteTrack-based multi-object tracking, rule-based object state estimation, structured dataset export, rule-based event parsing into `events.jsonl`, and a local playback + QA tool for completed sessions. Cloud services, multi-user systems, databases, multi-camera replay, SAM refinement tools, auto relabeling, and LLM-based QA are intentionally out of scope.

Stage 6.5 adds an event-stabilization layer on top of the raw event parser. It suppresses short enter/exit flicker, debounces `contact` / `separate`, and records suspected short-gap ID switches in session metadata and QA output without rewriting tracker identities.

Stage 7 adds four new annotation layers on top of the saved session: `utterances.jsonl`, `relations.jsonl`, `actions.jsonl`, and `reasoning.jsonl`. The reasoning layer uses DeepSeek in a post-alignment annotation path only. It is not used for real-time visual control.

Stage 7.1 formalizes the utterance layer as an independent data source. It supports manual text input, mock file import, and an ASR placeholder mode, and writes every utterance with timestamps into `utterances.jsonl`.

Stage 7.2 adds time-window alignment between each utterance and nearby actions, events, and visible objects. The result is written into `utterance_alignment.jsonl` and is intended as a structured input layer for future reasoning.

## Project Structure

```text
embodied_data_demo/
  app.py
  configs/
    runtime.yaml
  core/
    device.py
    logger.py
    pipeline.py
  camera/
    stream.py
    reader_worker.py
  tracking/
    tracker.py
    track_types.py
  dataset/
    session_manager.py
    writers.py
    schemas.py
    aggregators.py
  states/
    state_estimator.py
    state_rules.py
  events/
    event_types.py
    event_rules.py
    event_parser.py
    event_buffer.py
  language/
    utterance_types.py
    utterance_writer.py
    utterance_input.py
    alignment.py
    context_builder.py
  relations/
    relation_types.py
    relation_rules.py
    relation_builder.py
  actions/
    action_types.py
    action_rules.py
    action_builder.py
  reasoning/
    reasoning_types.py
    reasoning_builder.py
    llm_adapter.py
    prompt_builder.py
    normalizer.py
  review/
    session_loader.py
    playback_viewer.py
    qa_analyzer.py
    issue_manager.py
    overlays.py
  vision/
    segmenter.py
    renderer.py
  utils/
    fps.py
    metrics.py
    queue_buffer.py
```

## Environment Setup

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

On Apple Silicon, PyTorch with MPS is selected automatically when available. If your local PyTorch build does not provide MPS, the app falls back to CPU.

To enable real DeepSeek reasoning, export `DEEPSEEK_API_KEY` before collection. If the key is missing or the API call fails, the app falls back to a deterministic mock reasoning output so the pipeline remains runnable.

## Run

### Collection Mode

```bash
cd /Users/xxxiriea/Desktop/agent202604
source .venv/bin/activate
python -m embodied_data_demo.app --mode collect
```

### Qt Preview Mode

The new PySide6 preview path keeps the existing processing pipeline and file outputs, but replaces the main `cv2.imshow` preview with a Qt window that only displays the latest finished result.

Recommended environment for preview runs with hand pose:

```bash
cd /Users/xxxiriea/Desktop/agent202604
source .venv312/bin/activate
```

Start Qt preview with a camera:

```bash
python run_preview_qt.py --source 0 --ui-fps 15
```

Start Qt preview with a local mp4:

```bash
python run_preview_qt.py --source dataset/sessions/session_0012/raw/video/cam_front.mp4 --ui-fps 15
```

Qt preview controls:

- `Q`: quit
- `Space`: pause/resume preview refresh only
- `O`: toggle overlay

Behavior:

- The processing worker runs off the UI thread.
- The UI refreshes at a fixed 10/15/20 fps and only keeps the latest payload.
- If processing is faster than UI, old display frames are overwritten.
- If processing is slower, the UI keeps showing the most recent completed frame.

How to switch back to no-UI mode:

```bash
python -m embodied_data_demo.app --mode collect
```

Known limits of the first Qt preview version:

- The preview worker is a separate entrypoint and does not replace the legacy OpenCV review viewer yet.
- The live collect CLI still uses `cv2.imshow`; Qt preview is added as the new preferred live preview path.
- The Qt status panel only shows compact summaries, not full QA details.
- If `reasoning.jsonl` does not exist yet, the reasoning summary area stays empty.

### Review Mode

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001
```

Only generate `qa_report.json` without opening the viewer:

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001 --skip-viewer
```

### Guided Voice Test

There is also a standalone test script for the single task `Pick and Move Cup`:

```bash
python tools/guided_pick_cup_voice_test.py --voice-mode mock
```

This script does not modify the main `app.py` flow. It opens the camera, runs the existing detection / tracking / object-state stack, shows a task panel in the top-right corner, and writes utterances into a fresh session under the normal dataset directory.
The guided test window uses Chinese labels and Chinese task prompts.

Mock mode:

```bash
python tools/guided_pick_cup_voice_test.py --voice-mode mock
```

- `n`: type one utterance in the terminal and press Enter
- `q`: quit

Suggested flow:

1. Press `n` and enter `我要拿起杯子`
2. Pick up and move the cup in view
3. Press `n` again and enter `我已经把杯子移过去了`

Real mode:

```bash
python tools/guided_pick_cup_voice_test.py --voice-mode real
```

- startup: enter continuous listening mode automatically
- speech is transcribed locally with Whisper and written into `utterances.jsonl`
- `q`: quit

The first run may download the selected local Whisper model. The script also requires Python packages `openai-whisper` and `sounddevice`, and macOS microphone permission.

Current limitations:

- This script only targets one task: pick and move one cup.
- Task progression is driven by simple keywords plus cup movement heuristics.
- Real voice mode uses local Whisper rather than a cloud ASR service.
- Continuous speech segmentation is still heuristic and based on a simple energy threshold.
- v2 now adds minimal guided task behavior evidence: `cup_move_start`, `cup_move_end`, `cup_relocated`, plus `pick_up`, `move`, `place`.
- The first pass is intentionally task-specific and conservative; it is not a general multi-task action system.

P1 hand pose interaction evidence:

- Optional hand pose can now be enabled with `enable_hand_pose: true` in [runtime.yaml](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/configs/runtime.yaml).
- When enabled, collection and the standalone guided cup script will additionally write:
  - `annotations/hand_tracks.jsonl`
  - `annotations/hand_keypoints.jsonl`
  - `annotations/hand_object_contact.jsonl`
- Live collection and guided test windows will render a hand skeleton overlay on each frame.
- Review mode will load those files if they exist and render hand skeleton/contact summary during playback.
- Old sessions without hand files remain fully supported.

Hand contact proxy states:

- `far`
- `near`
- `probable_contact`
- `sustained_contact`

Current hand pose limitation:

- The first implementation uses MediaPipe Hands as an optional dependency.
- `requirements.txt` only installs `mediapipe` automatically on Python versions below 3.13 because upstream wheel support may be unavailable on Python 3.13.
- On the current Python 3.13 environment, leave `enable_hand_pose: false` unless you provide a compatible MediaPipe environment yourself.

### Guided Session Postprocess

After a guided voice test finishes, you can postprocess that session to refresh the guided task events/actions, generate behavior-aware `utterance_alignment.jsonl`, generate `reasoning.jsonl`, and refresh `review/qa_report.json`:

```bash
python tools/postprocess_session_reasoning.py --session dataset/sessions/session_0008
```

If you want to force mock reasoning during postprocess:

```bash
python tools/postprocess_session_reasoning.py --session dataset/sessions/session_0008 --reasoning-mode mock
```

Guided v2 summary:

- `events.jsonl` now contains guided task events: `cup_move_start`, `cup_move_end`, `cup_relocated`
- `actions.jsonl` now contains a minimal action chain: `pick_up`, `move`, `place`
- `utterance_alignment.jsonl` now prefers aligned actions first, then events, then objects
- reasoning prompts now include linked action/event summaries plus the fixed `Pick and Move Cup` task template
- review/QA now reports action counts, action-linked alignment ratio, event-linked alignment ratio, and known `next_expected_action` counts

Current limitations:

- Action boundaries are still heuristic and optimized for the single guided cup task.
- `pick_up` and `place` are coarse segments derived from motion transitions rather than contact sensing.
- If the cup track is unstable, guided task events can still be conservative or missing.

## Runtime Config

Edit [embodied_data_demo/configs/runtime.yaml](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/configs/runtime.yaml) to control:

- Camera and model: `camera_index`, `camera_id`, `frame_width`, `frame_height`, `model_name`, `conf_threshold`, `iou_threshold`
- Runtime and performance: `use_mps_if_available`, `show_fps`, `buffer_maxsize`, `enable_frame_drop`, `metrics_overlay`, `report_interval_sec`, `artificial_inference_delay_ms`
- Tracking: `enable_tracking`, `tracker_type`, `track_conf_threshold`, `track_low_threshold`, `new_track_threshold`, `track_buffer`, `match_threshold`, `fuse_score`, `tracker_frame_rate`, `relink_gap_frames`, `track_persistence`, `min_track_length`, `bbox_smoothing`
- Dataset export: `enable_dataset_writer`, `dataset_root`, `video_fps`, `save_video`, `save_frames_jsonl`, `save_tracks_jsonl`, `enable_object_state`
- Event parsing: `enable_event_parser`, `event_history_size`, `min_event_duration_frames`, `exit_absence_frames`, `approach_distance_threshold`, `contact_iou_threshold`, `contact_center_distance_threshold`, `enable_pick_place_rules`
- Event stabilization: `event_stabilization.enable`, `event_stabilization.enter_min_persist_frames`, `event_stabilization.exit_min_missing_frames`, `event_stabilization.contact_min_frames`, `event_stabilization.separate_min_frames`, `event_stabilization.id_switch_merge_window_frames`, `event_stabilization.id_switch_center_distance_px`, `event_stabilization.id_switch_iou_threshold`, `event_stabilization.suppress_flicker_events`
- Utterances: `enable_utterances`, `utterance_input_mode`, `utterance_mock_file`, `utterance_language`, `utterance_speaker`, `enable_utterance_writer`
- Language / relations / actions / reasoning: `enable_relations`, `enable_actions`, `enable_reasoning`, `reasoning_mode`, `llm_provider`, `llm_model`, `reasoning_window_ms`, `alignment_time_window_ms`, `action_overlap_threshold_ms`, `event_overlap_threshold_ms`, `mock_utterances`
  `reasoning_mode` supports `mock` and `llm`.
- Guided cup tuning: `guided_motion_threshold_px`, `guided_event_persistence_frames`, `guided_stabilization_window`, `guided_relocated_threshold_px`

## Stage-6 Capabilities

- Dedicated camera reader thread decoupled from inference.
- Bounded latest-frame buffer with frame dropping to avoid unbounded latency.
- YOLO11s-seg instance segmentation.
- ByteTrack-based multi-object tracking.
- Rule-based `object_state` estimation for every tracked object.
- Sessionized dataset export with `session.json`, `frames.jsonl`, `tracks.jsonl`, `events.jsonl`, and MP4 video.
- Rule-based event parsing for `enter`, `exit`, `move`, `stop`, `approach`, `contact`, `separate`, `pick`, and `place`.
- Event stabilization for `enter`, `exit`, `contact`, and `separate`, plus suspected ID-switch suppression counters.
- Mock or externally injected utterance writing into `utterances.jsonl`.
- Manual terminal utterance input during collection.
- Mock utterance file import from `.json`, `.jsonl`, or `.txt`.
- Reserved `asr_placeholder` mode for future ASR integration without requiring live ASR today.
- Frame-level relation export into `relations.jsonl` with `contact`, `support`, `left_of`, `right_of`, and `near`.
- Action abstraction into `actions.jsonl` with `reach`, `grasp`, `lift`, `carry`, `place`, and `release`.
- Structured reasoning generation into `reasoning.jsonl`, including consistency judgement, completeness judgement, and normalized annotation text.
- Review-mode session loader for completed sessions.
- OpenCV playback viewer with overlay rendering for frame, track, state, and event inspection.
- QA report generation into `review/qa_report.json`.
- Manual issue logging into `review/issues.json`.

## Output Directory Layout

Each collection run creates a new directory like:

```text
dataset/
  sessions/
    session_0001/
      meta/
        session.json
      raw/
        video/
          cam_front.mp4
      annotations/
        frames.jsonl
        tracks.jsonl
        events.jsonl
        utterances.jsonl
        utterance_alignment.jsonl
        relations.jsonl
        actions.jsonl
        reasoning.jsonl
      review/
        qa_report.json
        issues.json
```

The `review/` directory is created when review mode runs or when an issue is first recorded.

## Output Files

- `meta/session.json`
  Session metadata such as `session_id`, `camera_id`, start/end time, duration, fps, resolution, model, tracker, device, status, frame count, track count, and `event_stabilization_summary`.

- `raw/video/cam_front.mp4`
  Raw frame stream written by the processing pipeline before UI overlay.

- `annotations/frames.jsonl`
  One record per processed frame with tracked objects and `object_state`.

- `annotations/tracks.jsonl`
  One record per confirmed track with lifecycle summary, trajectory, quality, and `state_summary`.

- `annotations/events.jsonl`
  One record per emitted event with event type, temporal span, participants, evidence, and optional result payload.

- `annotations/utterances.jsonl`
  One record per manual, mock, or ASR-placeholder utterance with timeline metadata and ASR-normalized text.

- `annotations/utterance_alignment.jsonl`
  One record per utterance with linked actions, linked events, target object candidates, overlap range, and compact context summary.

- `annotations/relations.jsonl`
  One record per processed frame with a compact list of frame-level relations.

- `annotations/actions.jsonl`
  One record per abstracted action unit derived from events and object states.

- `annotations/reasoning.jsonl`
  One record per utterance with structured reasoning supervision and DeepSeek or mock LLM output.

- `review/qa_report.json`
  Session-level QA summary computed from saved annotations.

- `review/issues.json`
  Manual review notes appended during playback inspection.

## Review Mode

Review mode loads only saved session artifacts. It does not depend on live capture state.

### Supported Viewer Keys

- `space`: play / pause
- `a`: previous frame
- `d`: next frame
- `j`: previous event
- `k`: next event
- `u`: previous utterance
- `o`: next utterance
- `r`: next inconsistent or incomplete reasoning sample
- `f`: previous inconsistent or incomplete reasoning sample
- `g`: jump to a specific `frame_id`
- `t`: jump to the first frame of a specific `track_id`
- `e`: set or clear `event_type` filter
- `i`: append an issue into `review/issues.json`
- `b`: jump to the next detected bad-case frame
- `q`: quit

### Viewer Overlay Content

Review overlay shows:

- bbox
- `class_name + track_id`
- `motion_state`
- `visibility_state`
- `pose_state` / `semantic_state` when available
- current active event summary
- current active action summary
- current utterance summary
- current reasoning summary including `consistency`, `missing_fields`, and truncated `normalized_text`
- playback state, frame id, time, and issue count
- bad case summary from `qa_report.json`

## Frame / Track / Event Schema Overview

### `frames.jsonl`

Each frame record contains:

- `session_id`
- `frame_id`
- `timestamp_ms`
- `objects`

Each object contains:

- `track_id`
- `class_id`
- `class_name`
- `confidence`
- `bbox_xyxy`
- `center_xy`
- `area_px`
- `visibility`
- `occluded`
- `truncated`
- `object_state`

### `tracks.jsonl`

Each track record contains:

- `session_id`
- `track_id`
- `class_id`
- `class_name`
- `start_frame`
- `end_frame`
- `start_time_ms`
- `end_time_ms`
- `duration_ms`
- `num_frames`
- `avg_confidence`
- `trajectory`
- `quality`
- `state_summary`

### `events.jsonl`

Each event record contains:

- `session_id`
- `event_id`
- `event_type`
- `start_frame`
- `end_frame`
- `start_time_ms`
- `end_time_ms`
- `duration_ms`
- `participants`
- `evidence`
- `result`

### `reasoning.jsonl`

Each reasoning record contains:

- `reasoning_id`
- `session_id`
- `utterance_id`
- `linked_action_ids`
- `linked_event_ids`
- `target_object`
- `goal`
- `reason`
- `next_expected_action`
- `success_criterion`
- `consistency`
- `consistency_reason`
- `completeness`
- `missing_fields`
- `normalized_text`
- `follow_up_question`
- `confidence`

## QA Report

`review/qa_report.json` contains at least:

- `session_id`
- `duration_sec`
- `total_frames`
- `total_tracks`
- `total_events`
- `event_counts`
- `quality_summary`
- `flags`

`quality_summary` currently includes:

- `avg_objects_per_frame`
- `avg_track_duration_frames`
- `avg_track_duration`
- `id_switch_count`
- `short_tracks_ratio`
- `occluded_frames_ratio`
- `low_confidence_event_count`
- `suspected_id_switch_count`
- `suppressed_event_count`
- `short_gap_relink_count`
- `total_utterances`
- `utterance_alignment_success_ratio`
- `utterance_alignment_error_count`
- `alignment_with_actions_count`
- `alignment_with_actions_ratio`
- `alignment_with_events_count`
- `alignment_with_events_ratio`
- `false_event_count`
- `missed_event_count`
- `event_fragment_ratio`
- `total_reasoning_records`
- `reasoning_consistent_count`
- `reasoning_inconsistent_count`
- `reasoning_incomplete_count`
- `inconsistent_utterance_ratio`
- `incomplete_reasoning_ratio`
- `next_expected_action_known_count`

`qa_report.json` also includes `bad_case_summary`:

- `object_mis_detection`
- `track_drift`
- `event_split_error`
- `utterance_alignment_error`
- `wrong_target_object`

Current rule-based flags include:

- `possible_tracking_instability`
- `too_many_short_tracks`
- `excessive_occlusion`
- `suspicious_event_density`
- `reasoning_consistency_attention`
- `reasoning_completeness_attention`

## Stage-7.4 Review Integration

Stage 7.4 connects `utterances.jsonl`, `utterance_alignment.jsonl`, and `reasoning.jsonl` into the local review path.

During playback, the viewer now resolves the current frame timestamp against saved utterance and reasoning records, then shows a compact summary panel:

- current utterance text
- `consistency`
- abbreviated `missing_fields`
- truncated `normalized_text`

This is intentionally summary-only. The overlay is meant to help find bad samples quickly without covering the whole frame.

For targeted inspection:

- use `u` and `o` to jump between utterances
- use `r` and `f` to jump between reasoning samples that are `inconsistent` or have missing fields
- inspect `review/qa_report.json` for aggregate reasoning quality

## Stage-7 Language / Relation / Action / Reasoning Layers

The stage-7 stack is intentionally layered:

- `utterances.jsonl`: raw language supervision, from mock input or external injection.
- `relations.jsonl`: frame-level relation graph built from geometry and object states.
- `actions.jsonl`: robot-usable action units abstracted from events and state transitions.
- `reasoning.jsonl`: structured language reasoning aligned to actions and events.

The reasoning layer runs three explicit tasks:

- Thought-action consistency judgement: `consistent` / `inconsistent` / `uncertain`.
- Thought completeness judgement: whether goal, reason, and success criterion are present.
- Normalized annotation text generation: a short standardized Chinese summary rather than free-form CoT.

DeepSeek is used through a dedicated adapter. The prompt is compressed and JSON-oriented; the model never receives full raw session dumps or raw video. `reasoning_mode: mock` always uses deterministic fallback output. `reasoning_mode: llm` calls DeepSeek and falls back to mock output when `DEEPSEEK_API_KEY` is missing or the API call fails.

## Stage-7.3 Reasoning Layer

The reasoning layer consumes `utterance_alignment.jsonl` rather than performing fresh alignment during the LLM step. Each aligned utterance becomes one reasoning task with compact local context only.

The reasoning layer performs three structured tasks:

- consistency judgement: `consistent` / `inconsistent` / `uncertain`
- completeness judgement: whether `goal`, `reason`, and `success_criterion` are present
- normalized text generation: a short standardized Chinese annotation string

`reasoning.jsonl` contains one record per utterance with at least:

- `reasoning_id`
- `session_id`
- `utterance_id`
- `linked_action_ids`
- `linked_event_ids`
- `target_object`
- `goal`
- `reason`
- `next_expected_action`
- `success_criterion`
- `consistency`
- `consistency_reason`
- `completeness`
- `missing_fields`
- `normalized_text`
- `follow_up_question`
- `confidence`

## Issues File

`review/issues.json` stores a JSON array. Each issue contains:

- `issue_id`
- `frame_id`
- `time_ms`
- `type`
- `target`
- `note`

This is intended for manual acceptance notes such as wrong track IDs, missed contact, false pick, or poor object state.

## Stage-7.1 Utterance Layer

The utterance layer is now an independent structured input stream. It is designed so later alignment and reasoning stages can consume language data without depending on live ASR.

Supported input modes:

- `manual`: type a sentence in the terminal during collection and press Enter.
- `mock`: import utterances from `utterance_mock_file` or fallback inline `mock_utterances`.
- `asr_placeholder`: reserve the interface but emit no real ASR results yet.

`utterances.jsonl` includes at least:

- `utterance_id`
- `session_id`
- `speaker`
- `start_time_ms`
- `end_time_ms`
- `raw_text`
- `asr_text`
- `language`
- `source_type`

Manual input notes:

- Start collection normally.
- Keep the terminal focused or switch back to it.
- Type one utterance and press Enter.
- The record is written with session-relative timestamps.

Mock file notes:

- `.json`: either a list of utterance objects or `{ "utterances": [...] }`
- `.jsonl`: one utterance object per line
- `.txt`: either one utterance per line or `start_ms<TAB>end_ms<TAB>speaker<TAB>text`

## Stage-7.2 Utterance Alignment

The alignment layer keeps utterances from being isolated records. It does not do semantic reasoning; it only aligns by time and structured context.

Current alignment rule:

- Use the utterance `[start_time_ms, end_time_ms]` as the main window.
- Expand by the configured alignment buffer, currently reusing `reasoning_window_ms`.
- Any action or event whose time range overlaps the expanded window is linked.
- Target object candidates come from linked actions, linked events, and active non-human objects in overlapping frames.

`utterance_alignment.jsonl` contains at least:

- `utterance_id`
- `session_id`
- `start_time_ms`
- `end_time_ms`
- `linked_action_ids`
- `linked_event_ids`
- `target_object_candidates`
- `overlap_time_range`
- `context_summary`

Current limitation:

- Alignment is purely time-based and structured; it does not attempt strong semantic disambiguation.

## Stage-6.5 Event Stabilization

The raw rule-based event parser is intentionally sensitive to short temporal patterns. In practice, short edge-frame ID flicker can still create false `enter` / `exit` pairs or unstable `contact` / `separate` toggles. Stage 6.5 inserts a bounded second-pass stabilizer after parsing and before `events.jsonl` writing.

Current stabilization behavior:

- `enter` is emitted only after the same `track_id` remains visible for `enter_min_persist_frames`.
- `exit` is emitted only after the same `track_id` remains absent for `exit_min_missing_frames`.
- `contact` is emitted only after the geometric contact condition remains true for `contact_min_frames`.
- `separate` is emitted only after the geometric non-contact condition remains true for `separate_min_frames`.
- A suspected ID switch is recorded when an old track disappears and a new same-class track appears nearby within a short frame window.
- The stabilizer does not rewrite track IDs. It only suppresses likely boundary-frame pseudo events and records counters for QA.

`qa_report.json` now includes stabilization-oriented counters:

- `suspected_id_switch_count`: number of short-gap same-class relink candidates observed.
- `suppressed_event_count`: number of raw events dropped by the stabilizer.
- `short_gap_relink_count`: first-pass relink count for nearby short-gap enter/exit replacements.

## Current Limitations

- The saved raw video follows the processed latest-frame stream. Under heavy backpressure, dropped frames are not preserved in the MP4.
- `pose_state` and `semantic_state` remain heuristic.
- Event rules are tuned for higher precision than recall. Missing events are expected in cluttered scenes.
- Event stabilization suppresses short flicker but does not merge or rewrite the tracker output. Long ID fragmentation still appears as separate tracks.
- `utterances.jsonl` currently relies on mock input or external programmatic injection; there is no live ASR stack yet.
- Manual utterance mode uses terminal stdin, so it is intentionally simple and single-speaker.
- Relation and action rules are intentionally lightweight and should be treated as first-pass supervision, not final semantics.
- Reasoning quality depends on the alignment window and the quality of upstream actions and events.
- `contact` currently uses bbox IoU and center distance, not mask-overlap geometry.
- `pick` and `place` rely on simple actor-object assumptions using `person` / `hand`.
- Review mode currently uses OpenCV local windows, not a richer timeline UI.
- Hard termination such as `kill -9` can still leave final aggregated outputs incomplete because graceful close hooks cannot run.

## How To Verify Exported Data

After one run, inspect the newest session:

```bash
ls -R dataset/sessions
```

Inspect annotations:

```bash
head -n 3 dataset/sessions/session_0001/annotations/frames.jsonl
head -n 3 dataset/sessions/session_0001/annotations/tracks.jsonl
head -n 5 dataset/sessions/session_0001/annotations/events.jsonl
cat dataset/sessions/session_0001/meta/session.json
```

Inspect review outputs:

```bash
cat dataset/sessions/session_0001/review/qa_report.json
cat dataset/sessions/session_0001/review/issues.json
head -n 3 dataset/sessions/session_0001/annotations/utterances.jsonl
head -n 3 dataset/sessions/session_0001/annotations/utterance_alignment.jsonl
head -n 3 dataset/sessions/session_0001/annotations/relations.jsonl
head -n 3 dataset/sessions/session_0001/annotations/actions.jsonl
head -n 3 dataset/sessions/session_0001/annotations/reasoning.jsonl
```

## Stage-2 Test Method

1. Normal real-time run test

```bash
python -m embodied_data_demo.app --mode collect
```

Expected result:
- Camera opens successfully.
- Live segmentation appears in the window.
- The metrics panel updates continuously.
- Press `q` and verify the process exits cleanly.

2. Frame-drop behavior under slower inference

Set the following in [embodied_data_demo/configs/runtime.yaml](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/configs/runtime.yaml):

```yaml
buffer_maxsize: 1
enable_frame_drop: true
artificial_inference_delay_ms: 200.0
```

Expected result:
- The window keeps updating with fresh frames instead of visible lag.
- `dropped` increases over time.
- `queue size` remains bounded.

## Stage-3 Tracking Test Method

1. Single-object movement test

Move one object such as a cup or bottle across the frame.

Expected result:
- `track_id` stays mostly stable.
- Segmentation mask and bbox remain visible.

2. Two-object parallel test

Move two objects independently in the frame.

Expected result:
- Each object gets its own `track_id`.
- `tracked` in the metrics panel reflects confirmed tracks.

3. Short-occlusion recovery test

Temporarily occlude a tracked object and reveal it again.

Expected result:
- The tracker attempts to recover the original `track_id`.
- If recovery fails, the system continues running.

## Stage-4 Dataset Test Method

1. Single-session write test

Run the app once:

```bash
python -m embodied_data_demo.app --mode collect
```

Expected result:
- A new session directory is created automatically.
- `cam_front.mp4`, `frames.jsonl`, `tracks.jsonl`, `events.jsonl`, and `session.json` all exist after exit.

2. Long-running write stability test

Run the app for a longer session, for example 10 minutes.

Expected result:
- No crash during writing.
- JSONL files keep growing.
- The MP4 file remains playable after exit.

3. Object state completeness check

```bash
python - <<'PY'
import json
from pathlib import Path

session = sorted((Path('dataset') / 'sessions').iterdir())[-1]
frame_line = session.joinpath('annotations/frames.jsonl').open().readline()
track_line = session.joinpath('annotations/tracks.jsonl').open().readline()
print(json.loads(frame_line)['objects'][0]['object_state'])
print(json.loads(track_line)['state_summary'])
PY
```

Expected result:
- Every frame-level object has `object_state`.
- Every track-level record has `state_summary`.

## Stage-5 Event Test Method

1. `enter` / `exit` test

Start with an empty view, then bring an object into frame and remove it after a short pause.

Expected result:
- `events.jsonl` gets an `enter` event once the object is stably visible.
- `events.jsonl` gets an `exit` event once the object is absent for the configured debounce window.

2. `move` / `stop` test

Keep one object still, then move it, then stop it again.

Expected result:
- A `move` event is emitted after stable transition from static to moving.
- A `stop` event is emitted after stable transition from moving to static.

3. Hand approaching object test

Move a hand or person steadily toward an object without touching it immediately.

Expected result:
- An `approach` event is emitted when pairwise distance decreases consistently and enters the configured threshold.

4. Hand contact object test

Bring hand/person close enough to overlap or nearly overlap the object for a short stable period.

Expected result:
- A `contact` event is emitted once the rule persists across the debounce window.
- Moving away afterward should emit `separate`.

5. Simple pick-and-place test

Use a simple person-object scene:
- establish contact
- move the object while staying close
- then stop the object and separate

Expected result:
- `pick` is emitted only after contact plus object motion.
- `place` is emitted only after carrying-like behavior followed by stop plus separation.

6. Long-running stability test

Run the app for at least 10 minutes under normal use.

Expected result:
- No crash.
- `events.jsonl` remains parseable.
- Events do not spam every frame with duplicates.

## Stage-6.5 Event Stabilization Test Method

1. Short-occlusion enter / exit stability test

Temporarily occlude a tracked object for 1 to 2 frames and reveal it again.

Expected result:
- No new `enter` / `exit` pair is written for the brief flicker.
- `qa_report.json` may show a non-zero `suppressed_event_count`.

2. Boundary-frame ID switch test

Create a scene where a tracked object is briefly lost and immediately reacquired nearby as the same class.

Expected result:
- Short-gap `exit(old_id)` and `enter(new_id)` flicker is reduced.
- `session.json` and `qa_report.json` record `suspected_id_switch_count`.

3. `contact` / `separate` flicker suppression test

Move two objects near the contact threshold so they jitter around the boundary for a few frames.

Expected result:
- `contact` and `separate` do not alternate every frame.
- Only sustained contact changes are written to `events.jsonl`.

4. QA new-field generation test

After collection and review:

```bash
cat dataset/sessions/session_0001/meta/session.json
cat dataset/sessions/session_0001/review/qa_report.json
```

Expected result:
- `session.json` contains `event_stabilization_summary`.
- `qa_report.json` contains `suspected_id_switch_count`, `suppressed_event_count`, and `short_gap_relink_count`.

## Stage-7.1 Utterance Test Method

1. Manual utterance input test

Set in [runtime.yaml](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/configs/runtime.yaml):

```yaml
enable_utterances: true
utterance_input_mode: manual
```

Run collection, type one sentence in the terminal, then press Enter.

Expected result:
- `annotations/utterances.jsonl` is created.
- The new record has `source_type: "manual"` and non-empty `raw_text`.

2. Mock file import test

Create a mock file such as:

```json
[
  {
    "speaker": "user",
    "start_time_ms": 1000,
    "end_time_ms": 1800,
    "raw_text": "拿起杯子",
    "asr_text": "拿起杯子",
    "language": "zh-CN"
  }
]
```

Then set:

```yaml
enable_utterances: true
utterance_input_mode: mock
utterance_mock_file: /absolute/path/to/mock_utterances.json
```

Expected result:
- The mock utterance is imported at session start.
- The record has `source_type: "mock"`.

3. `utterances.jsonl` schema completeness test

```bash
python - <<'PY'
import json
from pathlib import Path
session = sorted((Path('dataset') / 'sessions').iterdir())[-1]
record = json.loads(session.joinpath('annotations/utterances.jsonl').open().readline())
required = [
    'utterance_id', 'session_id', 'speaker', 'start_time_ms', 'end_time_ms',
    'raw_text', 'asr_text', 'language', 'source_type'
]
print({key: key in record for key in required})
PY
```

Expected result:
- All required utterance fields are present.

4. Session-end writer close test

Run a short collection session and quit with `q`.

Expected result:
- The process exits cleanly.
- `utterances.jsonl` remains readable after exit.

## Stage-7.2 Alignment Test Method

1. Single-utterance time-alignment test

Run one short session with one utterance whose time overlaps one visible manipulation sequence.

Expected result:
- `utterance_alignment.jsonl` is generated.
- The record contains non-empty `linked_action_ids` or `linked_event_ids`.

2. Multi-utterance alignment test

Use two or more utterances at different times in the same session.

Expected result:
- Each utterance gets one alignment record.
- Different records can link to different actions, events, or object candidates.

3. Empty-result alignment test

Create an utterance whose time window does not overlap any action or event.

Expected result:
- The utterance still gets an alignment record.
- `linked_action_ids` and `linked_event_ids` may be empty, but the schema remains valid.

4. Alignment schema completeness test

```bash
python - <<'PY'
import json
from pathlib import Path
session = sorted((Path('dataset') / 'sessions').iterdir())[-1]
record = json.loads(session.joinpath('annotations/utterance_alignment.jsonl').open().readline())
required = [
    'utterance_id', 'session_id', 'start_time_ms', 'end_time_ms',
    'linked_action_ids', 'linked_event_ids', 'target_object_candidates',
    'overlap_time_range', 'context_summary'
]
print({key: key in record for key in required})
PY
```

Expected result:
- All required alignment fields are present.

## Stage-7 Test Method

1. Utterance mock-input test

Use the default `mock_utterances` block in [runtime.yaml](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/configs/runtime.yaml), then run collection once.

Expected result:
- `annotations/utterances.jsonl` is created.
- At least one utterance record is written with `speaker`, `raw_text`, `asr_text`, and `language`.

2. Utterance-action time-alignment test

Collect a short session whose mock utterance time overlaps visible manipulation events, then inspect:

```bash
head -n 5 dataset/sessions/session_0001/annotations/actions.jsonl
head -n 5 dataset/sessions/session_0001/annotations/reasoning.jsonl
```

Expected result:
- `reasoning.jsonl` includes non-empty `linked_action_ids` or `linked_event_ids` when the time window overlaps.

3. Relation generation test

Run a short session with two nearby objects or a hand-object interaction.

Expected result:
- `relations.jsonl` is generated.
- Relation entries include `contact`, `near`, `left_of`, `right_of`, or `support` when geometry matches.

4. Action abstraction test

Trigger a simple approach-contact-pick-place sequence.

Expected result:
- `actions.jsonl` contains `reach`, `grasp`, `lift`, and, when applicable, `carry`, `place`, or `release`.

5. Reasoning mock-LLM output test

Set:

```yaml
reasoning_mode: mock
```

Then run collection.

Expected result:
- The app logs that mock reasoning is being used.
- `reasoning.jsonl` is still generated with schema-valid records.

6. Reasoning schema completeness test

```bash
python - <<'PY'
import json
from pathlib import Path
session = sorted((Path('dataset') / 'sessions').iterdir())[-1]
line = session.joinpath('annotations/reasoning.jsonl').open().readline()
record = json.loads(line)
required = [
    'reasoning_id', 'utterance_id', 'linked_action_ids', 'linked_event_ids',
    'goal', 'reason', 'next_expected_action', 'success_criterion',
    'consistency', 'consistency_reason', 'completeness', 'missing_fields',
    'normalized_text', 'follow_up_question', 'confidence'
]
print({key: key in record for key in required})
PY
```

Expected result:
- All required reasoning fields are present.
- `qa_report.json` includes `total_utterances` and reasoning-related counts.

## Stage-7.3 Reasoning Test Method

1. Mock LLM reasoning test

Set:

```yaml
enable_reasoning: true
reasoning_mode: mock
```

Expected result:
- `reasoning.jsonl` is generated for each aligned utterance.
- No external API key is required.

2. Reasoning schema completeness test

Inspect one record in `annotations/reasoning.jsonl`.

Expected result:
- It contains `consistency`, `completeness`, and `normalized_text`.

3. Consistency judgement sample test

Use one utterance whose alignment includes linked actions.

Expected result:
- The reasoning record contains `consistency`.
- `consistency_reason` is non-empty.

4. Completeness judgement sample test

Use one short utterance missing explicit reason or success criterion.

Expected result:
- `missing_fields` is populated.
- `completeness` booleans reflect the missing pieces.

5. Normalized text generation test

Expected result:
- `normalized_text` is present and non-empty.
- The text is short, structured, and not a free-form long chain of thought.

## Stage-6 Review Test Method

1. Single-session load test

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001 --skip-viewer
```

Expected result:
- The session loads successfully.
- `review/qa_report.json` is generated.

2. Video playback and overlay display test

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001
```

Expected result:
- The video opens locally.
- Overlay shows bbox, `track_id`, object state, and active event summary.

3. Event jump test

While in the viewer:
- press `j` and `k`
- optionally set an event filter with `e`

Expected result:
- Viewer jumps to previous or next event start frame.
- Filtering constrains navigation to the selected event type.

4. `qa_report.json` generation test

After review mode runs:

```bash
cat dataset/sessions/session_0001/review/qa_report.json
```

Expected result:
- Report contains `session_id`, totals, `event_counts`, `quality_summary`, and `flags`.

5. `issues.json` write test

While paused in the viewer, press `i` and enter issue details.

Expected result:
- `review/issues.json` is created if missing.
- New issue is appended without deleting existing ones.

6. Missing or corrupted file error-handling test

Temporarily rename or corrupt one of:
- `meta/session.json`
- `annotations/frames.jsonl`
- `annotations/tracks.jsonl`
- `annotations/events.jsonl`
- `raw/video/cam_front.mp4`

Then rerun review mode.

Expected result:
- Review mode exits with a clear error message indicating which file is missing or invalid.

## Stage-7.4 Review + Reasoning Test Method

1. Session loader utterance and reasoning load test

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001 --skip-viewer
```

Expected result:
- Review mode loads `utterances.jsonl`, `utterance_alignment.jsonl`, and `reasoning.jsonl` when present.
- `review/qa_report.json` includes reasoning-related counts.

2. Playback reasoning overlay display test

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0001
```

Expected result:
- The overlay shows the current utterance text when the frame timestamp overlaps an utterance.
- The overlay shows `consistency`, abbreviated `missing_fields`, and truncated `normalized_text`.

3. QA reasoning statistics generation test

```bash
python - <<'PY'
import json
from pathlib import Path
session = sorted((Path('dataset') / 'sessions').iterdir())[-1]
report = json.loads(session.joinpath('review/qa_report.json').read_text())
for key in [
    'total_utterances',
    'total_reasoning_records',
    'reasoning_consistent_count',
    'reasoning_inconsistent_count',
    'reasoning_incomplete_count',
    'inconsistent_utterance_ratio',
    'incomplete_reasoning_ratio',
]:
    print(key, report['quality_summary'].get(key))
PY
```

Expected result:
- All reasoning quality fields exist in `quality_summary`.

4. Inconsistent and incomplete sample navigation test

While in the viewer:
- press `r` to jump to the next inconsistent or incomplete reasoning sample
- press `f` to jump to the previous one
- press `u` and `o` to move across utterance windows

Expected result:
- The viewer jumps to frame timestamps associated with the selected utterance or reasoning sample.
- The overlay panel updates to the matching utterance and reasoning summary.

## Guided Pick Cup v2 Test Method

1. Single guided test task-event generation test

```bash
python tools/guided_pick_cup_voice_test.py --voice-mode real --whisper-model tiny
python tools/postprocess_session_reasoning.py --session dataset/sessions/session_0008 --reasoning-mode mock
python - <<'PY'
import json
from pathlib import Path
session = Path('dataset/sessions/session_0008')
events = [json.loads(line) for line in session.joinpath('annotations/events.jsonl').open() if line.strip()]
print([item['event_type'] for item in events])
PY
```

Expected result:
- At least one guided task event exists.
- A successful move sequence should usually produce `cup_move_start` and `cup_relocated`.

2. `actions.jsonl` generation test

```bash
python - <<'PY'
import json
from pathlib import Path
session = Path('dataset/sessions/session_0008')
actions = [json.loads(line) for line in session.joinpath('annotations/actions.jsonl').open() if line.strip()]
print([item['action_type'] for item in actions])
PY
```

Expected result:
- At least one action exists.
- A normal successful sample should usually contain `pick_up`, `move`, and `place`.

3. Behavior-aware utterance alignment test

```bash
python - <<'PY'
import json
from pathlib import Path
session = Path('dataset/sessions/session_0008')
records = [json.loads(line) for line in session.joinpath('annotations/utterance_alignment.jsonl').open() if line.strip()]
for record in records:
    print(record['utterance_id'], record.get('alignment_strategy'), record['linked_action_ids'], record['linked_event_ids'])
PY
```

Expected result:
- `linked_action_ids` or `linked_event_ids` is no longer always empty.
- `alignment_strategy` should prefer `action` or `event` when behavior evidence exists.

4. Reasoning consistency and `next_expected_action` improvement test

```bash
python - <<'PY'
import json
from pathlib import Path
session = Path('dataset/sessions/session_0008')
records = [json.loads(line) for line in session.joinpath('annotations/reasoning.jsonl').open() if line.strip()]
for record in records:
    print(record['utterance_id'], record['consistency'], record['next_expected_action'], record['normalized_text'])
PY
```

Expected result:
- Guided samples should no longer all collapse to `uncertain` / `unknown`.
- When aligned actions exist, `next_expected_action` should usually be a known action such as `move`, `place`, or `complete`.

5. QA report new statistics test

```bash
python - <<'PY'
import json
from pathlib import Path
session = Path('dataset/sessions/session_0008')
report = json.loads(session.joinpath('review/qa_report.json').read_text())
for key in [
    'total_actions',
    'alignment_with_actions_count',
    'alignment_with_actions_ratio',
    'alignment_with_events_count',
    'alignment_with_events_ratio',
    'reasoning_consistent_count',
    'reasoning_incomplete_count',
    'next_expected_action_known_count',
]:
    print(key, report['quality_summary'].get(key))
PY
```

Expected result:
- All guided v2 behavior-alignment and reasoning fields exist in `quality_summary`.

## P0 Pick-and-Move-Cup Stability Test Method

1. Tracking stability test

Run several short guided cup sessions, then inspect:

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0008 --skip-viewer
cat dataset/sessions/session_0008/review/qa_report.json
```

Expected result:
- `quality_summary.id_switch_count`, `short_tracks_ratio`, and `avg_track_duration` are present.
- `bad_case_summary.track_drift` is present and can be used to classify unstable tracking samples.

2. Guided event stability test

```bash
python tools/postprocess_session_reasoning.py --session dataset/sessions/session_0008 --reasoning-mode mock
python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path('dataset/sessions/session_0008/review/qa_report.json').read_text())
print(report['quality_summary']['false_event_count'])
print(report['quality_summary']['missed_event_count'])
print(report['quality_summary']['event_fragment_ratio'])
PY
```

Expected result:
- `false_event_count`, `missed_event_count`, and `event_fragment_ratio` are present.
- A stable single cup move sample should keep these values low.

3. Utterance alignment stability test

```bash
python - <<'PY'
import json
from pathlib import Path
report = json.loads(Path('dataset/sessions/session_0008/review/qa_report.json').read_text())
print(report['quality_summary']['utterance_alignment_success_ratio'])
print(report['quality_summary']['utterance_alignment_error_count'])
PY
```

Expected result:
- `utterance_alignment_success_ratio` and `utterance_alignment_error_count` are present.
- Guided cup sessions should align utterances to actions/events rather than object-only windows when behavior evidence exists.

4. Bad case summary and jump test

```bash
python -m embodied_data_demo.app --mode review --session dataset/sessions/session_0008
```

Expected result:
- Overlay shows `bad_case_summary`.
- Press `b` to jump to the next detected bad-case frame.

## P0 / P1 Scope Summary

P0 changes are already wired into both the main collection program and the guided cup test path.

Main program coverage:

- [app.py](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/app.py) collect mode
- [pipeline.py](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/core/pipeline.py)
- [tracker.py](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/tracking/tracker.py)
- [alignment.py](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/language/alignment.py)
- review / QA modules

Guided test coverage:

- [guided_pick_cup_voice_test.py](/Users/xxxiriea/Desktop/agent202604/tools/guided_pick_cup_voice_test.py)
- [guided_pick_cup_task_events.py](/Users/xxxiriea/Desktop/agent202604/tools/guided_pick_cup_task_events.py)
- [guided_pick_cup_action_builder.py](/Users/xxxiriea/Desktop/agent202604/embodied_data_demo/actions/guided_pick_cup_action_builder.py)
- [postprocess_session_reasoning.py](/Users/xxxiriea/Desktop/agent202604/tools/postprocess_session_reasoning.py)

What P0 changed:

- stabilized object tracking for the cup scene with relink, persistence, min track length, and bbox smoothing
- reduced event jitter for `cup_move_start` / `cup_move_end` / `cup_relocated`
- made utterance alignment behavior-aware instead of object-only
- added bad-case taxonomy and bad-case jump support in review

What P0 does in practice:

- fewer ID switches
- fewer short noisy tracks
- fewer false move boundaries
- fewer utterances aligned to unrelated behavior
- faster review of failure cases

P1 hand pose interaction evidence:

- adds optional hand pose detection with left/right identity
- writes:
  - `hand_tracks.jsonl`
  - `hand_keypoints.jsonl`
  - `hand_object_contact.jsonl`
- adds live and review skeleton overlay
- adds a hand-object contact proxy with:
  - `far`
  - `near`
  - `probable_contact`
  - `sustained_contact`
- guided and main action builders can now consume hand-contact evidence
- old sessions without these files remain compatible

What P1 does in practice:

- gives the pipeline a geometric interaction evidence layer without introducing hand action recognition
- makes action parsing less dependent on cup motion alone
- lets actions and reasoning use “hand was near / probably touching / sustained contact” as structured evidence

Current compatibility note:

- P1 uses MediaPipe Hands as an optional dependency.
- The existing `.venv` is Python 3.13, where MediaPipe wheel support is unreliable.
- A separate Python 3.12 environment is recommended for real P1 runs with hand pose enabled.
- This workspace now includes [`.venv312`](/Users/xxxiriea/Desktop/agent202604/.venv312), which has been validated with `torch`, `ultralytics`, `openai-whisper`, and `mediapipe`.
- For hand-pose-enabled runs, activate it with:

```bash
source /Users/xxxiriea/Desktop/agent202604/.venv312/bin/activate
```
