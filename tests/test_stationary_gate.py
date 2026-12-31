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


# ===========================================================================
# GROUP 3 — v0.2.0 dataset-mining capture layer (M5-M8)
#   REQ-017..024 / AC-017..AC-026 (AC-016 permanently retired)
# ===========================================================================

_HAS_CAPTURE = hasattr(pp, "resolve_capture_dir") and hasattr(
    pp, "write_stationary_capture_annotation"
)
capture_required = pytest.mark.skipif(
    not _HAS_CAPTURE, reason="capture layer not yet implemented (M5-M7)"
)


def _capture_args(tmp_path, **kw):
    """_Args with the capture layer enabled and the audit dir pointed at tmp."""
    base = dict(
        stationary_gate_enable=True,
        stationary_streak_threshold=3,
        stationary_capture_enable=True,
        stationary_capture_near_miss_fraction=0.8,
        stationary_capture_retention_days=30,
        stationary_gate_audit_dir=str(tmp_path),
    )
    base.update(kw)
    return _Args(**base)


def _frame(h=120, w=160):
    return np.full((h, w, 3), 90, dtype=np.uint8)


def _run_capture_cycle(store, args, boxes, img, confs=None, clss=None):
    n = len(boxes)
    confs = confs if confs is not None else [0.8] * n
    clss = clss if clss is not None else [0] * n
    types = [0] * n
    motionesses = [0.0] * n
    return pp.filter_stationary_objects(
        boxes, confs, clss, types, motionesses, store, args, "TEST_CAM", img=img
    )


# --- AC-017 — capture enable flag + config-sourced output dir (env over default) ---

@capture_required
def test_ac017_env_var_overrides_default_json_dir(tmp_path, monkeypatch):
    """AC-017: SPACENORM_STATIONARY_GATE_AUDIT_DIR wins over the default.json key."""
    env_dir = str(tmp_path / "from_env")
    cfg_dir = str(tmp_path / "from_cfg")
    args = _capture_args(tmp_path, stationary_gate_audit_dir=cfg_dir)
    monkeypatch.setenv("SPACENORM_STATIONARY_GATE_AUDIT_DIR", env_dir)
    assert pp.resolve_capture_dir(args) == env_dir
    monkeypatch.delenv("SPACENORM_STATIONARY_GATE_AUDIT_DIR", raising=False)
    assert pp.resolve_capture_dir(args) == cfg_dir


# --- AC-018 — capture layer fully inert when disabled ---

@capture_required
def test_ac018_capture_inert_when_disabled(tmp_path):
    """AC-018: with capture disabled, a suppressed box writes NO files."""
    args = _capture_args(tmp_path, stationary_capture_enable=False,
                         stationary_streak_threshold=2)
    store = pp.StationaryTrackStore()
    img = _frame()
    for _ in range(4):  # enough to suppress
        out = _run_capture_cycle(store, args, [_box(50, 50)], img)
    assert len(out[0]) == 0  # gate still suppresses
    # zero side effects: no near_miss/filtered subdirs with content
    for kind in ("near_miss", "filtered"):
        d = os.path.join(str(tmp_path), kind)
        assert not (os.path.isdir(d) and os.listdir(d)), f"{kind} must be empty"


@capture_required
def test_ac018_capture_inert_when_no_frame(tmp_path):
    """AC-018 (frame path): capture enabled but img=None writes nothing."""
    args = _capture_args(tmp_path, stationary_streak_threshold=2)
    store = pp.StationaryTrackStore()
    for _ in range(4):
        _run_cycle(store, args, [_box(50, 50)])  # helper passes no img
    for kind in ("near_miss", "filtered"):
        d = os.path.join(str(tmp_path), kind)
        assert not (os.path.isdir(d) and os.listdir(d))


# --- AC-019 — full-threshold save trigger (filtered pre-label) ---

@capture_required
def test_ac019_full_threshold_saves_filtered(tmp_path):
    """AC-019: streak reaching the full threshold saves a filtered pre-label."""
    args = _capture_args(tmp_path, stationary_streak_threshold=3,
                         stationary_capture_near_miss_fraction=0.9)
    store = pp.StationaryTrackStore()
    img = _frame()
    for _ in range(4):
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    filtered = os.path.join(str(tmp_path), "filtered")
    jpgs = [f for f in os.listdir(filtered) if f.endswith(".jpg")]
    txts = [f for f in os.listdir(filtered) if f.endswith(".txt")]
    assert len(jpgs) == 1 and len(txts) == 1, "exactly one filtered pre-label"


# --- AC-020 — near-miss-fraction save trigger (near-miss pre-label) ---

@capture_required
def test_ac020_near_miss_fraction_saves_near_miss(tmp_path):
    """AC-020: streak reaching ceil(fraction*threshold) saves a near-miss."""
    # threshold 5, fraction 0.8 -> near-miss fires at streak ceil(4.0)=4.
    # cycle 1 creates the track at streak 0; streak then increments 1,2,3,4 on
    # cycles 2..5, so 5 cycles reach streak 4 (near-miss) but not 5 (filtered).
    args = _capture_args(tmp_path, stationary_streak_threshold=5,
                         stationary_capture_near_miss_fraction=0.8)
    store = pp.StationaryTrackStore()
    img = _frame()
    for _ in range(5):
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    near = os.path.join(str(tmp_path), "near_miss")
    filtered = os.path.join(str(tmp_path), "filtered")
    assert os.path.isdir(near) and len(
        [f for f in os.listdir(near) if f.endswith(".jpg")]
    ) == 1, "near-miss saved at the fraction threshold"
    assert not (os.path.isdir(filtered) and [
        f for f in os.listdir(filtered) if f.endswith(".jpg")
    ]), "filtered must NOT fire before the full threshold"


# --- AC-021 — one-shot flags set-on-save (no duplicate save) ---

@capture_required
def test_ac021_one_shot_no_duplicate_save(tmp_path):
    """AC-021: a growing streak saves each class of pre-label at most once."""
    args = _capture_args(tmp_path, stationary_streak_threshold=3,
                         stationary_capture_near_miss_fraction=0.5)
    store = pp.StationaryTrackStore()
    img = _frame()
    for _ in range(8):  # streak keeps growing past both thresholds
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    near = [f for f in os.listdir(os.path.join(str(tmp_path), "near_miss"))
            if f.endswith(".jpg")]
    filtered = [f for f in os.listdir(os.path.join(str(tmp_path), "filtered"))
                if f.endswith(".jpg")]
    assert len(near) == 1, f"one-shot near-miss, got {len(near)}"
    assert len(filtered) == 1, f"one-shot filtered, got {len(filtered)}"
    t = list(store.tracks())[0]
    assert t.near_miss_saved is True and t.filtered_saved is True


# --- AC-022 — one-shot flags reset on streak reset ---

@capture_required
def test_ac022_flags_reset_on_streak_reset(tmp_path):
    """AC-022: a streak reset (size move) clears both one-shot flags, enabling
    a fresh capture after the track re-stabilises."""
    args = _capture_args(tmp_path, stationary_streak_threshold=2,
                         stationary_capture_near_miss_fraction=0.5,
                         stationary_size_tol=0.15)
    store = pp.StationaryTrackStore()
    img = _frame()
    # stabilise -> both flags set
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)], img)
    t = list(store.tracks())[0]
    assert t.near_miss_saved and t.filtered_saved
    first_filtered = len([f for f in os.listdir(
        os.path.join(str(tmp_path), "filtered")) if f.endswith(".jpg")])
    # move (size jump) -> streak reset -> both flags cleared
    _run_capture_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)], img)
    t = list(store.tracks())[0]
    assert t.stationary_streak == 0
    assert t.near_miss_saved is False and t.filtered_saved is False
    # re-stabilise -> a fresh filtered capture is written (count grows)
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)], img)
    second_filtered = len([f for f in os.listdir(
        os.path.join(str(tmp_path), "filtered")) if f.endswith(".jpg")])
    assert second_filtered > first_filtered, "fresh capture after re-stabilise"


# --- AC-023 — dedicated annotation writer; make_yolo_annotation_file byte-identical ---

_YOLO_INFERENCE_PATH = os.path.join(_HERE, "utils", "yolo_inference.py")


@capture_required
def test_ac023_dedicated_writer_uses_real_class_label(tmp_path):
    """AC-023: the dedicated writer emits the REAL class id as the YOLO label,
    unlike make_yolo_annotation_file()'s background/person status code."""
    out = tmp_path / "ann.txt"
    boxes = [[10, 20, 50, 80]]
    clss = [5]  # real detected class id
    pp.write_stationary_capture_annotation(str(out), boxes, clss, 160, 120)
    line = out.read_text().strip().split()
    assert line[0] == "5", "label must be the real class id, not a status code"
    # normalized center/size sanity
    assert 0.0 <= float(line[1]) <= 1.0
    assert 0.0 <= float(line[2]) <= 1.0


@capture_required
def test_ac023_existing_writer_not_imported_or_modified():
    """AC-023: make_yolo_annotation_file stays byte-identical and the capture
    layer does not call it. Source-inspection check on both modules."""
    # 1) make_yolo_annotation_file source is unchanged in signature/body shape
    with open(_YOLO_INFERENCE_PATH) as f:
        yolo_src = f.read()
    assert "def make_yolo_annotation_file(" in yolo_src
    # it still encodes the status-code label mapping (type -> label), i.e. not
    # touched by this SPEC.
    assert "if type == 1 or type == 2 or type == 3:" in yolo_src
    # 2) post_processing never CALLS make_yolo_annotation_file. A mention of the
    #    name in a docstring (explaining it is deliberately NOT reused) is fine;
    #    what AC-023 forbids is a call. A call requires the name to be bound in
    #    post_processing's namespace -- assert it is NOT imported/defined there.
    assert not hasattr(pp, "make_yolo_annotation_file"), (
        "capture layer must NOT import/bind make_yolo_annotation_file"
    )
    # AST-level confirmation: no Call whose function name is
    # make_yolo_annotation_file anywhere in post_processing.py.
    import ast
    with open(_PP_PATH) as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            assert name != "make_yolo_annotation_file", (
                "capture layer must NOT call make_yolo_annotation_file"
            )


# --- AC-024 — pre-labels are review-only + frame/annotation pairing ---

@capture_required
def test_ac024_frame_annotation_pairing_and_camera_key(tmp_path):
    """AC-024: each saved frame pairs with a matching-stem .txt carrying the
    originating camera key."""
    args = _capture_args(tmp_path, stationary_streak_threshold=2,
                         stationary_capture_near_miss_fraction=0.9)
    store = pp.StationaryTrackStore()
    img = _frame()
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    filtered = os.path.join(str(tmp_path), "filtered")
    jpgs = [f for f in os.listdir(filtered) if f.endswith(".jpg")]
    assert len(jpgs) == 1
    stem = jpgs[0][:-4]
    assert os.path.isfile(os.path.join(filtered, f"{stem}.txt")), "paired .txt"
    assert "TEST_CAM" in stem, "frame stem carries the camera key"


@capture_required
def test_ac024_review_only_no_auto_ingestion():
    """AC-024 / REQ-021: no capture code path feeds pre-labels into a
    training/eval pipeline automatically (source-inspection)."""
    with open(_PP_PATH) as f:
        pp_src = f.read()
    # the capture helpers write to disk only; no training/eval imports or calls.
    for banned in ("model.train", ".fit(", "train_loader", "evaluate("):
        assert banned not in pp_src, f"no auto-ingestion path ({banned})"


# --- AC-025 / AC-026 — web viewer (listing + server-side render; read-only) ---

_DETECTION_PATH = os.path.join(_HERE, "spacenorm_obj_detection.py")


@capture_required
def test_ac025_viewer_routes_exist_and_render_server_side():
    """AC-025: the two viewer routes exist and the render route draws the box
    server-side via the existing BBoxVisualization.draw_bboxes (source-check)."""
    with open(_DETECTION_PATH) as f:
        src = f.read()
    assert '@app.route("/stationary_audit")' in src, "listing route exists"
    assert "/stationary_audit/view/" in src, "server-side render route exists"
    assert "vis_global.draw_bboxes(" in src, (
        "render route draws boxes server-side with the existing visualizer"
    )
    # no client-side JS in the viewer surface
    assert "<script" not in src.lower(), "no client-side JavaScript in viewer"


@capture_required
def test_ac026_viewer_read_only_wrt_runtime_and_config():
    """AC-026: the viewer routes only READ the capture dir -- they never write
    frames, mutate track stores, or touch default.json (source-inspection of
    the two route bodies)."""
    with open(_DETECTION_PATH) as f:
        src = f.read()
    # isolate the viewer route block
    start = src.index('@app.route("/stationary_audit")')
    end = src.index("PKG_NAME = Path(__file__).parent.name")
    viewer = src[start:end]
    # read-only: no writes/mutations in the viewer block (reading a .txt via
    # open(..., "r") is allowed; only write/mutation primitives are banned).
    for banned in ("cv2.imwrite", "os.remove", "os.makedirs", 'open(txt_path, "w"',
                   "StationaryTrackStore", "default.json", ".add(", "store."):
        assert banned not in viewer, f"viewer must not perform: {banned}"
    # the only open() in the viewer is a read
    assert 'open(txt_path, "r")' in viewer, "annotation .txt is opened read-only"
    # it does use read-only primitives
    assert "cv2.imread(" in viewer and "os.listdir(" in viewer
