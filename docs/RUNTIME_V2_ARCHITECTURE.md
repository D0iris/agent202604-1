# Runtime V2 Architecture

## Goal

`runtime_v2/` is the only directory for new runtime architecture work.
It replaces the old synchronous real-time loop with a bounded, event-driven pipeline.

## P0 Scope

P0 intentionally does not call any LLM.
It focuses on:

- stable video/audio capture
- continuous raw recording
- low-frequency perception
- rule-based issue detection
- event compression
- short template feedback
- debounce, cooldown, TTL, and priority

## Core Boundary

The pipeline is split into isolated stages:

1. `capture/`
2. `recorder/`
3. `perception/`
4. `rules/`
5. `events/`
6. `guidance/`
7. `feedback/`

Each stage communicates only through structured packets and bounded queues.

## Why The Recorder Path Must Not Wait For LLM

Raw collection is the irreversible part of the system.
If the recorder path waits on reasoning, UI, or remote inference:

- frames can be dropped before being saved
- audio continuity can break
- timestamp ordering becomes unreliable
- queue backpressure can push latency into capture
- a slow or failed LLM call can corrupt the collection session

For that reason:

- capture writes to recorder queues first
- recorder workers are independent from guidance
- perception may skip processing frames
- feedback may be dropped by TTL
- future LLM calls are restricted to event-level summaries only

The system is therefore recorder-first, not reasoner-first.

## Main Data Flow

`video_capture -> video_recorder_queue -> video_recorder`

`video_capture -> frame_queue -> perception_worker`

`video_capture -> quality_frame_queue -> quality_worker -> quality_state_queue -> perception_worker -> rule_engine`

`audio_capture -> audio_recorder_queue -> audio_recorder`

`audio_capture -> audio_queue -> perception_worker`

`perception_worker -> rule_engine -> event_aggregator -> event_queue`

`guidance_manager -> feedback_queue -> feedback_worker`

`perception_worker -> realtime/narration.jsonl`

`rule_engine -> reason_llm_request_queue -> reason_llm_classifier -> session_state`

## Updated Runtime Graph

```mermaid
flowchart LR
    VC["video_capture"] --> VRQ["video_recorder_queue"]
    VRQ --> VR["video_recorder"]
    VC --> FQ["frame_queue"]
    FQ --> PW["perception_worker"]
    VC --> QFQ["quality_frame_queue"]
    QFQ --> QW["quality_worker"]
    QW --> QSQ["quality_state_queue"]
    QSQ --> PW
    AC["audio_capture"] --> ARQ["audio_recorder_queue"]
    ARQ --> AR["audio_recorder"]
    AC --> AQ["audio_queue"]
    AQ --> PW
    PW --> RE["rule_engine"]
    RE --> EQ["event_queue"]
    EQ --> GM["guidance_manager"]
    GM --> FBQ["feedback_queue"]
    FBQ --> FBW["feedback_worker"]
    RE --> RQ["reason_llm_request_queue"]
    RQ --> RLC["reason_llm_classifier"]
    RLC --> SS["session_state"]
    PW --> NAR["realtime/narration.jsonl"]
```

## Queue Rules

- All queues are bounded.
- `frame_queue` and `audio_queue` may drop oldest pending processing items.
- Recorder queues do not silently drop raw data.
- If a recorder queue overflows, runtime_v2 stops the session instead of pretending recording succeeded.

The same rule applies to the new quality and reason branches:

- `quality_frame_queue` may drop analysis frames
- `reason_llm_request_queue` may skip low-value requests
- neither branch is allowed to backpressure capture or recorder workers

## Reason Schema

`runtime_v2/reason/reason_schema.py` defines a narrow schema for purpose classification:

```json
{
  "reason_type": "goal|efficiency|correction|verification|preparation|none",
  "confidence": 0.0,
  "source": "rule|llm",
  "utterance": "..."
}
```

The runtime no longer asks a binary question such as "did the user say a reason".
It asks a narrower one:

- which `reason_type` best matches this utterance

Rule-first detection runs in `reason_rule_detector.py`.
Only if the keyword path fails does `reason_llm_classifier.py` classify the utterance asynchronously.

`reason_window_tracker.py` then keeps the latest 3 utterances and treats reason as present if at least one recent utterance contains a valid reason classification.

Example:

```json
{
  "utterance": "先把杯子扶稳一点，方便后面移动。",
  "reason_type": "efficiency",
  "confidence": 0.88,
  "source": "rule"
}
```

This reduces false `missing_reason` prompts when the operator explains intent one sentence later instead of immediately.

## Quality Detection

`runtime_v2/quality/blur_detector.py` uses Laplacian variance:

```text
blur_score = var(Laplacian(gray_frame))
```

Categories:

- `sharp` when `blur_score > 120`
- `acceptable` when `blur_score > 80`
- `blurry` otherwise

The quality branch runs at a reduced sampling rate from `quality_worker.py`.
Default configuration uses `quality_check_fps = 5`, so a 30 FPS stream only sends about one sampled frame every 200 ms into the blur path.

`blur_window.py` keeps a 1-second rolling window and computes `blurry_ratio`:

- `blurry_ratio > 0.30` -> warning
- `blurry_ratio > 0.50` -> high risk

`camera_check_stage.py` adds a 2-second pre-task readiness test using:

- blur score
- brightness
- hand visibility
- object visibility

Pass condition:

- `blur_score > 80`
- `hand_visible == True`
- `object_visible == True`
- held continuously for 2 seconds

Failure prompt:

`请调整相机位置或擦拭镜头。`

Quality issues intentionally outrank reasoning issues.
For example:

- `camera_blur` -> `high`
- `missing_reason` -> `medium`

If both happen at once, the runtime sends the quality prompt first.

## P1 LLM Path

P1 is now implemented as an async event-level branch:

- `should_call_llm(event)` gates calls
- `llm_request_queue` decouples LLM latency from recording
- `guidance/llm_responder.py` consumes only minimal event summaries
- outputs are normalized to:
  - `decision`
  - `message`
  - `ttl_ms`

The request payload is restricted to:

```json
{
  "event_id": "...",
  "timestamp": 12.84,
  "utterance": "...",
  "spoken_object": "...",
  "manipulated_object": "...",
  "coarse_action": "...",
  "missing_slots": ["..."],
  "risk_flags": ["..."]
}
```

The LLM remains downstream of event aggregation and must never receive frames directly.

## P2 Offline Pipeline

P2 is now implemented under `offline_pipeline/`:

- `annotation_runner.py`
- `alignment.py`
- `quality_scoring.py`
- `session_loader.py`
- `replay_extractor.py`

Outputs are written under each session's `offline/` directory:

- `manifest.json`
- `frame_evidence.jsonl`
- `object_tracks.jsonl`
- `hand_tracks.jsonl`
- `hand_keypoints.jsonl`
- `hand_object_contact.jsonl`
- `action_segments.jsonl`
- `alignment.jsonl`
- `thought_annotations.jsonl`
- `task_phases.jsonl`
- `subgoals.jsonl`
- `quality_score.json`
- `acceptance_report.json`
- `annotation_summary.json`

The pipeline keeps three data layers separate:

1. raw collection data under `raw/`
2. realtime correction events under `realtime/`
3. offline annotation/scoring outputs under `offline/`

The offline path now replays raw video and regenerates offline evidence instead of only consuming realtime events.
That logic remains separate from the real-time runtime.

Offline acceptance now includes blur hard rules:

- `blurry_ratio > 0.50` -> `review_major`
- `blurry_ratio > 0.65` -> `reject_rerecord`

## Current Data Contract

`raw/`

- egocentric video stream
- raw audio stream

`realtime/`

- `events.jsonl`
- `narration.jsonl`
- `feedback/feedback.jsonl`
- `metrics/metrics.jsonl`

`offline/`

- frame-level visual evidence
- object tracks
- hand tracks and keypoints
- hand-object contact states
- action segments
- utterance-to-action alignment
- thought annotations
- task phases
- subgoals
- quality scoring and acceptance

This split is intentional:

- realtime is for collection correction
- offline is for high-quality relabeling and acceptance
- neither path can block raw recording

## Quality Demo

Run the Chinese pick-cup runtime:

```bash
./.venv/bin/python -m runtime_v2.main --config configs/runtime_v2_pick_cup_test.yaml
```

During the run you should see:

- a preview window
- `语音状态`
- an audio level bar
- short Chinese guidance
- quality prompts when blur persists

Then run offline scoring:

```bash
LATEST_SESSION="$(ls -td dataset_v2/sessions/runtime_v2_pick_cup_* | head -n 1)"
./.venv/bin/python -m offline_pipeline.annotation_runner --session "$LATEST_SESSION" --config configs/offline_pipeline.yaml
```

Check:

- `offline/quality_score.json`
- `offline/acceptance_report.json`
