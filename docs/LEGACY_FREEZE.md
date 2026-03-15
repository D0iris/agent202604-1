# Legacy Freeze

## Status

The current root-level implementation is now treated as `legacy`.
It remains runnable for comparison, regression checks, and data-format reference.
New architecture work must not be added to the legacy main loop.

## Why Legacy Is Frozen

The existing real-time path is tightly coupled around a synchronous processing chain:

- capture
- latest-frame buffering
- perception / tracking
- rule parsing
- rendering / preview
- optional language and reasoning side paths

That coupling makes it unsuitable as the base for the next runtime goals:

- asynchronous event-driven scheduling
- bounded queue isolation between stages
- recorder-first guarantees
- event-level guidance
- future non-blocking LLM integration

Continuing to patch the legacy loop would increase blocking paths and make runtime behavior harder to reason about.

## What Counts As Legacy

The following code and entrypoints are treated as legacy, even when they remain in place at repo root for compatibility:

- `/Users/xxxiriea/Desktop/agent202604-1/embodied_data_demo/`
- `/Users/xxxiriea/Desktop/agent202604-1/runtime/`
- `/Users/xxxiriea/Desktop/agent202604-1/ui/`
- `/Users/xxxiriea/Desktop/agent202604-1/tools/`
- `/Users/xxxiriea/Desktop/agent202604-1/run_preview_qt.py`
- `/Users/xxxiriea/Desktop/agent202604-1/README.md` sections that describe the old collect/review flow

The old code is intentionally left runnable in place. This is a light freeze, not a destructive relocation.

## Allowed Changes In Legacy

Only these two change types are allowed:

1. Fix fatal bugs that prevent the legacy path from running.
2. Extract reusable, low-coupling capabilities into `shared/`.

Examples of reusable capabilities that may be extracted:

- logger
- config loading
- timestamp helpers
- schema / data records
- detector wrappers
- ASR or utterance-input wrappers
- audio / video writers
- prompt or template constants
- general utilities

## Disallowed Changes In Legacy

The following must not be added to legacy:

- new product features
- new runtime scheduling behavior
- new async LLM chains
- new event queues
- new feedback orchestration
- new reasoning control flow in the frame loop
- any design that keeps frame-level LLM calls in the live path

## New Development Boundary

All new runtime architecture work belongs under:

- `/Users/xxxiriea/Desktop/agent202604-1/runtime_v2/`
- `/Users/xxxiriea/Desktop/agent202604-1/shared/`
- `/Users/xxxiriea/Desktop/agent202604-1/offline_pipeline/`

`runtime_v2` may import from `shared`.
`runtime_v2` must not depend on legacy runtime loops.
`shared` must stay thin and capability-focused.
