import math
from types import SimpleNamespace

from services.vision_service import VisionService, _count_reversals


def point(x=0.5, y=0.5, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def face_result(faces=None):
    return SimpleNamespace(
        face_landmarks=faces or [], facial_transformation_matrixes=[]
    )


def hand_result(first_x, second_x):
    return SimpleNamespace(
        hand_landmarks=[[point(x)] * 21 for x in (first_x, second_x)],
        gestures=[
            [SimpleNamespace(category_name="Closed_Fist", score=0.9)],
            [SimpleNamespace(category_name="Open_Palm", score=0.9)],
        ],
    )


def test_wave_uses_the_open_palms_landmarks():
    service = VisionService()
    for frame, fist_x in enumerate((0.2, 0.4, 0.2, 0.4)):
        result = service._analyze_gesture(
            face_result(), hand_result(fist_x, 0.6), 10 + frame * 0.1
        )
        assert result.type == "none"


def test_second_open_palm_can_wave():
    service = VisionService()
    for frame, palm_x in enumerate((0.2, 0.4, 0.2, 0.4)):
        result = service._analyze_gesture(
            face_result(), hand_result(0.6, palm_x), 10 + frame * 0.1
        )
    assert result.type == "wave"


def test_second_palm_can_wave_while_both_palms_are_open():
    service = VisionService()
    for frame, palm_x in enumerate((0.2, 0.4, 0.2, 0.4)):
        hands = hand_result(0.6, palm_x)
        hands.gestures[0][0].category_name = "Open_Palm"
        result = service._analyze_gesture(face_result(), hands, 10 + frame * 0.1)
    assert result.type == "wave"


def test_handedness_preserves_wave_history_when_detection_order_changes():
    service = VisionService()
    for frame, palm_x in enumerate((0.2, 0.4, 0.2, 0.4)):
        hands = hand_result(0.6, palm_x)
        hands.gestures[0][0].category_name = "Open_Palm"
        hands.handedness = [
            [SimpleNamespace(category_name="Left")],
            [SimpleNamespace(category_name="Right")],
        ]
        if frame % 2:
            hands.hand_landmarks.reverse()
            hands.gestures.reverse()
            hands.handedness.reverse()
        result = service._analyze_gesture(face_result(), hands, 10 + frame * 0.1)
    assert result.type == "wave"


def test_closed_or_disappearing_palms_clear_their_history():
    service = VisionService()
    service._analyze_gesture(face_result(), hand_result(0.6, 0.2), 10)
    assert service._hand_x_hist
    hands = hand_result(0.6, 0.4)
    hands.gestures[1][0].category_name = "Closed_Fist"
    service._analyze_gesture(face_result(), hands, 10.1)
    assert not service._hand_x_hist
    service._analyze_gesture(face_result(), hand_result(0.6, 0.2), 10.2)
    service._analyze_gesture(
        face_result(), SimpleNamespace(hand_landmarks=[], gestures=[]), 10.3
    )
    assert not service._hand_x_hist


def test_multiple_faces_do_not_share_a_head_movement_history():
    service = VisionService()
    people = [[point(), point(x)] for x in (0.2, 0.8)]
    hands = SimpleNamespace(hand_landmarks=[], gestures=[])
    for frame in range(6):
        faces = people if frame % 2 == 0 else list(reversed(people))
        result = service._analyze_gesture(
            face_result(faces), hands, 10 + frame * 0.1
        )
        assert result.type == "none"
    assert {x for _, x, _ in service._nose_hist} == {0.2}


def test_tracked_face_can_shake_its_head_among_multiple_faces():
    service = VisionService()
    hands = SimpleNamespace(hand_landmarks=[], gestures=[])
    for frame, nose_x in enumerate((0.2, 0.3, 0.2, 0.3)):
        people = [[point(), point(nose_x)], [point(), point(0.8)]]
        faces = people if frame % 2 == 0 else list(reversed(people))
        result = service._analyze_gesture(
            face_result(faces), hands, 10 + frame * 0.1
        )
    assert result.type == "shake_head"


def test_large_face_position_change_resets_head_history():
    service = VisionService()
    hands = SimpleNamespace(hand_landmarks=[], gestures=[])
    for frame, nose_x in enumerate((0.2, 0.8, 0.2, 0.8)):
        result = service._analyze_gesture(
            face_result([[point(), point(nose_x)]]), hands, 10 + frame * 0.1
        )
        assert result.type == "none"


def test_single_face_can_still_shake_its_head():
    service = VisionService()
    hands = SimpleNamespace(hand_landmarks=[], gestures=[])
    for frame, nose_x in enumerate((0.2, 0.3, 0.2, 0.3)):
        result = service._analyze_gesture(
            face_result([[point(), point(nose_x)]]), hands, 10 + frame * 0.1
        )
    assert result.type == "shake_head"


def test_shoulder_angle_uses_frame_aspect_ratio():
    service = VisionService()
    landmarks = [point() for _ in range(33)]
    landmarks[0] = point(y=0.1)
    landmarks[11] = point(x=0.7, y=0.5)
    landmarks[12] = point(
        x=0.3, y=0.5 - 0.4 * (1920 / 1080) * math.tan(math.radians(8))
    )
    pose = SimpleNamespace(pose_landmarks=[landmarks])
    service._analyze_posture(face_result(), pose, 10, 1920, 1080)
    result = service._analyze_posture(face_result(), pose, 14, 1920, 1080)
    assert result.shoulder_alignment == 8.0
    assert result.type == "normal"


def test_missing_body_is_unknown_posture_not_normal():
    service = VisionService()
    landmarks = [point() for _ in range(33)]
    landmarks[0] = point(y=0.1)
    landmarks[11] = point(x=0.7, y=0.5)
    landmarks[12] = point(x=0.3, y=0.5 + 0.4 * math.tan(math.radians(20)))
    service._analyze_posture(face_result(), SimpleNamespace(pose_landmarks=[landmarks]), 10, 1, 1)
    result = service._analyze_posture(face_result(), SimpleNamespace(pose_landmarks=[]), 11, 1, 1)
    assert result.type == "unknown"
    assert result.confidence == 0.0
    assert service._posture_issue_since == {}


def test_reversals_measure_return_motion_from_the_actual_extreme():
    assert _count_reversals([0, 0.1, 0.13, 0.045, 0.075, 0.14], 0.08) == 2


def test_small_motion_still_requires_minimum_amplitude():
    assert _count_reversals([0, 0.02, 0, 0.03, 0.01], 0.08) == 0


def test_initial_motion_uses_extremes_before_direction_is_established():
    assert _count_reversals([0.03, 0, 0.07, 0, 0.07], 0.06) == 2
