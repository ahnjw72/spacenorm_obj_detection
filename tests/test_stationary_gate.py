"""
Tests for SPEC-STATIONARY-GATE-001 — geometric stationary-object suppression gate.

Two groups:

1. PRESERVE (characterization) — capture the EXISTING behaviour of
   ``check_bb_on_background()`` (its 5-list return contract and index
   alignment) so the new gate, wired downstream, cannot silently break it.
   These assert current behaviour, not desired behaviour (DDD PRESERVE step).

2. GATE — verify the new geometric gate against the acceptance criteria
   (AC-002/004/005/006/012/013/014/015) plus the pixel-free / independence
   structural checks. These are new specification tests for new code.

Run inside the ``PyTorch`` conda env (needs cv2 + numpy):

    conda activate PyTorch && python -m pytest tests/test_stationary_gate.py -v
"""

import importlib.util
import logging
import os

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Standalone module load (the package has heavy import-time side effects we
# don't want in a unit test; load post_processing.py by path instead).
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PP_PATH = os.path.join(_HERE, "utils", "post_processing.py")

_spec = importlib.util.spec_from_file_location("pp_under_test", _PP_PATH)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


class _Args:
    """Minimal stand-in for the flattened cfg/args namespace."""

    def __init__(self, **kw):
        self.conf_thresh1_background = 0.7
        self.conf_thresh2_background = 0.95
        self.background_thresh1 = 5.0
        self.background_thresh2 = 2.0
        self.background_thresh3 = 1.0
        self.spacenorm_device_key = "TEST_CAM"
        # gate params
        self.stationary_gate_enable = True
        self.stationary_streak_threshold = 3
        self.stationary_pos_tol = 8.0
        self.stationary_size_tol = 0.15
        self.stationary_max_misses = 5
        for k, v in kw.items():
            setattr(self, k, v)


# ===========================================================================
# GROUP 1 — PRESERVE / characterization of check_bb_on_background()
# ===========================================================================

def _make_frame(h=120, w=160):
    # a mid-grey frame; MOG2 behaviour is deterministic enough for the
    # contract checks below (we assert on the shape/length contract, not on
    # the exact type values which depend on the background model state).
    return np.full((h, w, 3), 127, dtype=np.uint8)


def _fresh_mog2():
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgbg = cv2.createBackgroundSubtractorMOG2()
    return kernel, fgbg


def test_characterize_check_bb_on_background_returns_five_lists():
    """PRESERVE: check_bb_on_background returns exactly 5 parallel lists."""
    kernel, fgbg = _fresh_mog2()
    img = _make_frame()
    boxes = [[10, 10, 40, 40], [80, 60, 110, 100]]
    confs = [0.8, 0.9]
    clss = [0, 0]
    args = _Args()

    out = pp.check_bb_on_background(img, boxes, confs, clss, False, args, kernel, fgbg)
    assert isinstance(out, tuple)
    assert len(out) == 5, "contract: (boxes, confs, clss, types, motionesses)"


def test_characterize_check_bb_on_background_lists_index_aligned():
    """PRESERVE: all 5 returned lists are equal length and index-aligned."""
    kernel, fgbg = _fresh_mog2()
    img = _make_frame()
    boxes = [[10, 10, 40, 40], [80, 60, 110, 100], [5, 5, 20, 20]]
    confs = [0.8, 0.9, 0.65]
    clss = [0, 0, 0]
    args = _Args()

    nb, nc, ncl, types, motionesses = pp.check_bb_on_background(
        img, boxes, confs, clss, False, args, kernel, fgbg
    )
    n = len(nb)
    assert len(nc) == n
    assert len(ncl) == n
    assert len(types) == n
    assert len(motionesses) == n


def test_characterize_check_bb_on_background_empty_input():
    """PRESERVE: empty input yields five empty lists (no crash)."""
    kernel, fgbg = _fresh_mog2()
    img = _make_frame()
    nb, nc, ncl, types, motionesses = pp.check_bb_on_background(
        img, [], [], [], False, args=_Args(), kernel=kernel, fgbg=fgbg
    )
    assert nb == [] and nc == [] and ncl == []
    assert types == [] and motionesses == []


# ===========================================================================
# GROUP 2 — GATE specification tests (new code)
# ===========================================================================

# These exercise the new gate function + track store added in M2/M3.
# They are skipped gracefully until those symbols exist, so this file can be
# committed in the PRESERVE step and run RED before GREEN.

_HAS_GATE = hasattr(pp, "filter_stationary_objects") and hasattr(
    pp, "StationaryTrackStore"
)

gate_required = pytest.mark.skipif(
    not _HAS_GATE, reason="gate not yet implemented (M2/M3)"
)


def _box(cx, cy, half_w=15, half_h=20):
    """Build an xyxy box centred at (cx, cy)."""
    return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]


def _run_cycle(store, args, boxes, confs=None, clss=None, types=None, motionesses=None):
    n = len(boxes)
    confs = confs if confs is not None else [0.8] * n
    clss = clss if clss is not None else [0] * n
    types = types if types is not None else [0] * n
    motionesses = motionesses if motionesses is not None else [0.0] * n
    return pp.filter_stationary_objects(
        boxes, confs, clss, types, motionesses, store, args, key="TEST_CAM"
    )


@gate_required
def test_ac011_one_store_per_camera_and_record_fields():
    """AC-011 (structural): track record carries the required fields."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    tracks = list(store.tracks())
    assert len(tracks) == 1
    t = tracks[0]
    for field in ("bbox", "centroid", "size", "stationary_streak", "miss_count"):
        assert hasattr(t, field), f"track record missing field {field}"


@gate_required
def test_ac012_greedy_match_assigns_correct_track():
    """AC-012: a detection near a track's last centroid matches that track."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    track_id_before = id(list(store.tracks())[0])
    # move 3px (< pos_tol 8) -> same track, not a new one
    _run_cycle(store, args, [_box(52, 51)])
    tracks = list(store.tracks())
    assert len(tracks) == 1, "should match the existing track, not create a new one"
    assert id(tracks[0]) == track_id_before


@gate_required
def test_ac013_in_tolerance_match_increments_streak():
    """AC-013: an in-tolerance re-match increments stationary_streak."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    s0 = list(store.tracks())[0].stationary_streak
    _run_cycle(store, args, [_box(51, 50)])  # within tol
    s1 = list(store.tracks())[0].stationary_streak
    assert s1 == s0 + 1


@gate_required
def test_ac014_unmatched_detection_creates_new_track_streak_zero():
    """AC-014: a detection matching no track creates a new track at streak 0."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    # a detection far away (> pos_tol) -> new track
    _run_cycle(store, args, [_box(50, 50), _box(130, 100)])
    tracks = list(store.tracks())
    assert len(tracks) == 2
    new = [t for t in tracks if abs(t.centroid[0] - 130) < 5]
    assert len(new) == 1
    assert new[0].stationary_streak == 0


@gate_required
def test_ac002_streak_suppression():
    """AC-002: after threshold consecutive stationary cycles, box is suppressed."""
    args = _Args(stationary_streak_threshold=3)
    store = pp.StationaryTrackStore()
    suppressed = None
    for _ in range(4):
        boxes, confs, clss, types, motionesses = _run_cycle(store, args, [_box(50, 50)])
        suppressed = (boxes, confs, clss, types, motionesses)
    # by the 4th cycle the streak has reached threshold -> box removed
    assert len(suppressed[0]) == 0, "box should be suppressed once streak >= threshold"


@gate_required
def test_ac003_suppression_is_logged(caplog):
    """AC-003: every suppression emits an INFO log with camera key + box coords."""
    args = _Args(stationary_streak_threshold=2)
    store = pp.StationaryTrackStore()
    with caplog.at_level(logging.INFO, logger=pp.logger.name):
        out = None
        for _ in range(3):
            out = _run_cycle(store, args, [_box(50, 50)])
    assert len(out[0]) == 0  # suppressed
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    hit = [m for m in msgs if "TEST_CAM" in m and ("50" in m or "stationary" in m.lower())]
    assert hit, f"expected a suppression log with camera key + box; got {msgs!r}"


@gate_required
def test_ac004_size_change_resets_streak_on_matched_track():
    """AC-004 / REQ-010: a matched detection whose SIZE delta exceeds tolerance
    resets that track's stationary_streak to 0 (match radius == pos_tol, so the
    position-exceed reset path is reached via size delta on an in-position match).
    """
    args = _Args(stationary_streak_threshold=5, stationary_size_tol=0.15)
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)])
    _run_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)])  # streak grows
    assert list(store.tracks())[0].stationary_streak >= 1
    # same centroid (in position tol) but box grows ~67% in width -> size delta
    # exceeds 0.15 -> matched track, streak reset (REQ-010).
    _run_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)])
    t = list(store.tracks())[0]
    assert t.stationary_streak == 0


@gate_required
def test_ac004_position_jump_not_suppressed():
    """AC-004 (position path): a detection that jumps beyond the match radius
    (stationary_pos_tol) becomes a NEW track at streak 0, so it is NOT
    suppressed until a fresh streak re-accumulates. The AC's guarantee -- "the
    box is NOT suppressed" -- holds for the position-move case via a new track,
    while the old track survives as a transient miss (REQ-012).
    """
    args = _Args(stationary_streak_threshold=3, stationary_max_misses=5)
    store = pp.StationaryTrackStore()
    # accumulate a streak at (50,50)
    for _ in range(3):
        _run_cycle(store, args, [_box(50, 50)])
    # now jump 40px (> pos_tol 8): a new track is created at (90,50), streak 0
    boxes, confs, clss, types, motionesses = _run_cycle(store, args, [_box(90, 50)])
    # the jumped detection is NOT suppressed (fresh track, streak 0)
    assert len(boxes) == 1
    jumped = [t for t in store.tracks() if abs(t.centroid[0] - 90) < 5]
    assert len(jumped) == 1 and jumped[0].stationary_streak == 0


@gate_required
def test_ac005_flicker_tolerance_does_not_reset_streak():
    """AC-005 / REQ-016: transient misses (K < max_misses) keep streak + track."""
    args = _Args(stationary_streak_threshold=10, stationary_max_misses=5)
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    _run_cycle(store, args, [_box(50, 50)])
    streak_before = list(store.tracks())[0].stationary_streak
    assert streak_before >= 1
    # 2 unmatched cycles (flicker), K=2 < max_misses=5
    _run_cycle(store, args, [])
    _run_cycle(store, args, [])
    tracks = list(store.tracks())
    assert len(tracks) == 1, "track must survive transient flicker"
    assert tracks[0].stationary_streak == streak_before, "streak must NOT reset on flicker"
    # re-match -> streak resumes incrementing
    _run_cycle(store, args, [_box(50, 50)])
    assert list(store.tracks())[0].stationary_streak == streak_before + 1


@gate_required
def test_ac006_track_eviction_at_max_misses():
    """AC-006: a track unmatched for max_misses consecutive cycles is dropped."""
    args = _Args(stationary_max_misses=3)
    store = pp.StationaryTrackStore()
    _run_cycle(store, args, [_box(50, 50)])
    assert len(list(store.tracks())) == 1
    for _ in range(3):  # max_misses consecutive misses
        _run_cycle(store, args, [])
    assert len(list(store.tracks())) == 0, "track should be evicted at max_misses"


@gate_required
def test_ac015_output_list_length_index_consistency_after_suppression():
    """AC-015: all five parallel lists stay equal-length + index-aligned."""
    args = _Args(stationary_streak_threshold=3)
    store = pp.StationaryTrackStore()
    # one box will go stationary and be suppressed; a second moving box survives
    out = None
    moving_cx = 120
    for _ in range(4):
        moving_cx += 20  # keep this one moving so it is never suppressed
        boxes = [_box(50, 50), _box(moving_cx % 150 + 5, 90)]
        confs = [0.81, 0.77]
        clss = [0, 1]
        types = [0, 2]
        motionesses = [1.1, 2.2]
        out = _run_cycle(store, args, boxes, confs, clss, types, motionesses)
    boxes, confs, clss, types, motionesses = out
    n = len(boxes)
    assert len(confs) == n
    assert len(clss) == n
    assert len(types) == n
    assert len(motionesses) == n
    # the stationary box (centroid 50,50) was suppressed; the surviving box
    # keeps its originally-paired conf/cls/type/motioness.
    assert n == 1
    assert confs[0] == 0.77
    assert clss[0] == 1
    assert types[0] == 2
    assert motionesses[0] == 2.2


@gate_required
def test_ac007_disable_flag_passthrough():
    """AC-007 (unit): with the gate disabled, detections pass through unchanged.

    The enable-flag guard lives at the call site (M4), but the gate function
    itself must also be a pure pass-through when invoked with the flag off, so
    the guard + function agree.
    """
    args = _Args(stationary_gate_enable=False, stationary_streak_threshold=1)
    store = pp.StationaryTrackStore()
    out = None
    for _ in range(5):
        out = _run_cycle(store, args, [_box(50, 50)])
    # never suppressed regardless of how long it sits, and no bookkeeping leak
    assert len(out[0]) == 1
