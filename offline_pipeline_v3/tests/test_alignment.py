from offline_pipeline_v3.multimodal_retrieval.narration_clip_retriever import retrieve_candidate_clips


def test_retrieval_returns_candidate_clips():
    records = retrieve_candidate_clips(
        session_id="s1",
        pipeline_version="offline_pipeline_v3",
        narration_records=[{"utterance_id": "u1", "timestamp_ms": 1000.0}],
        clip_embeddings=[
            {"clip_id": "c1", "start_ms": 0.0, "end_ms": 2000.0},
            {"clip_id": "c2", "start_ms": 2000.0, "end_ms": 4000.0},
        ],
        action_segments=[{"start_ms": 500.0, "end_ms": 1500.0}],
        task_target_object="cup",
        top_k=2,
    )
    assert records[0]["candidate_clips"]
