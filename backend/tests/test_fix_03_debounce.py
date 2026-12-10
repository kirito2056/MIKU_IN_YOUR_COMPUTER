from schemas.vision import EnvironmentInfo, FacesInfo
from services.vision_service import VisionService


def analyze(service, detected, now):
    return service._analyze_events(
        FacesInfo(count=int(detected), detected=detected),
        EnvironmentInfo(light="normal", light_level=0.5, motion=False),
        now,
    )


def test_face_departure_waits_from_first_missing_observation():
    service = VisionService()
    service._face_present = True
    analyze(service, True, 10)
    assert not analyze(service, False, 20).face_disappeared
    assert not analyze(service, False, 20.5).face_disappeared
    assert analyze(service, False, 21.1).face_disappeared


def test_read_gap_restarts_pending_face_debounce():
    service = VisionService()
    service._face_present = True
    analyze(service, True, 10)
    analyze(service, False, 10.5)
    service._face_changed_at = None
    assert not analyze(service, False, 30).face_disappeared
    assert analyze(service, False, 31.1).face_disappeared


def test_reappearing_face_cancels_pending_departure():
    service = VisionService()
    service._face_present = True
    analyze(service, True, 10)
    analyze(service, False, 10.5)
    analyze(service, True, 10.9)
    assert not analyze(service, False, 12).face_disappeared
    assert analyze(service, False, 13.1).face_disappeared
