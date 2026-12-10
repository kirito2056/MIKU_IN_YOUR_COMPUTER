from schemas.vision import Eye1Schema, PostureInfo, generate_eye1_summary


def test_unobserved_posture_is_representable():
    posture = PostureInfo(type="unknown", confidence=0.0)

    assert posture.model_dump()["type"] == "unknown"
    assert posture.head_angle is None
    assert posture.shoulder_alignment is None


def test_summary_describes_unobserved_posture():
    eye1 = Eye1Schema(
        timestamp=0,
        frame_id=0,
        faces={"count": 0, "detected": False},
        gesture={"type": "none", "confidence": 0, "hand_count": 0},
        posture={"type": "unknown", "confidence": 0},
        environment={"light": "normal", "light_level": 0.5, "motion": False},
        events={},
        summary="",
    )

    assert generate_eye1_summary(eye1) == "얼굴 없음, 자세 관측 불가"
