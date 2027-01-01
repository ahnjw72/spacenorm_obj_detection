"""
Tests for SPEC-STATIONARY-GATE-001 — geometric stationary-object suppression,
MERGED into check_bb_on_background() (v0.3.0).

Architecture (v0.3.0): the geometric stationary bookkeeping (formerly the
separate filter_stationary_objects() gate) is absorbed INTO
check_bb_on_background()'s per-box loop. The function gains a ``store`` parameter
(the per-camera StationaryTrackStore). For each box it consults the store
inline, OR's the geometric-stationary signal into its background-candidate
determination, and routes the result through its EXISTING confidence ladder
(args.conf_thresh1_background / conf_thresh2_background, the type -1/-2 override).
A geometrically-stationary HIGH-confidence box is KEPT via the inherited-confidence
override (field-bug fix, REQ-025); a stationary box below the override is
suppressed and logged (REQ-014/015). filter_stationary_objects() is RETIRED.

Groups:

1. PRESERVE (characterization) — the EXISTING motioness/MOG2 behaviour of
   check_bb_on_background() with NO store (gate absent). These assert the
   motioness path is byte-identical in behaviour to the pre-SPEC code
   (AC-007/AC-008). A real MOG2 fgbg is used.

2. GATE — the merged geometric signal, exercised via check_bb_on_background()
   with a store and a CONTROLLABLE fgmask (a fake fgbg) so the geometric signal
   is isolated from the MOG2 motioness path. Covers AC-002 (suppress-below /
   KEEP-at-or-above the existing confidence ladder — both the field-bug
   regression and the suppress case), AC-003/004/005/006/008/009/011..015.

3. CAPTURE — the v0.2.0 dataset-mining layer + the v0.3.0 filename-outcome
   suffix (AC-017..026, REQ-022 reword).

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


def _make_frame(h=120, w=160, fill=127):
    # a mid-grey frame; MOG2 behaviour is deterministic enough for the
    # contract checks below (we assert on the shape/length contract, not on
    # the exact type values which depend on the background model state).
    return np.full((h, w, 3), fill, dtype=np.uint8)


def _fresh_mog2():
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fgbg = cv2.createBackgroundSubtractorMOG2()
    return kernel, fgbg


def _box(cx, cy, half_w=15, half_h=20):
    """Build an xyxy box centred at (cx, cy)."""
    return [cx - half_w, cy - half_h, cx + half_w, cy + half_h]


# ---------------------------------------------------------------------------
# A controllable fgbg test double: its .apply() returns a foreground mask whose
# value is ``motion_level`` everywhere, so cv2.morphologyEx leaves it untouched
# (a uniform mask) and check_bb_on_background()'s motioness for every box equals
# ``motion_level``. This isolates the geometric signal from the MOG2 path: by
# picking motion_level relative to the background thresholds we control which
# motioness branch a non-stationary box takes, independent of real pixels.
# ---------------------------------------------------------------------------
class _FakeFgbg:
    def __init__(self, h, w, motion_level):
        self._mask = np.full((h, w), int(motion_level), dtype=np.uint8)

    def apply(self, img):
        return self._mask


def _identity_kernel():
    # a 1x1 kernel makes MORPH_OPEN a no-op, so the uniform fake mask survives.
    return np.ones((1, 1), dtype=np.uint8)


def _run_gate_cycle(store, args, boxes, confs=None, clss=None,
                    motion_level=10, img=None, h=120, w=160):
    """Run one merged check_bb_on_background() cycle with a controllable
    motioness (via the fake fgbg) and the geometric store wired in.

    motion_level=10 is > background_thresh1 (5.0) by default, so a NON-stationary
    box takes the type-0 ('object') path and is kept — letting the geometric
    signal be the sole driver of suppression in the gate tests below.
    """
    n = len(boxes)
    confs = confs if confs is not None else [0.8] * n
    clss = clss if clss is not None else [0] * n
    frame = img if img is not None else _make_frame(h, w)
    fgbg = _FakeFgbg(h, w, motion_level)
    kernel = _identity_kernel()
    return pp.check_bb_on_background(
        frame, boxes, confs, clss, False, args, kernel, fgbg,
        store=store,
    )


# ===========================================================================
# GROUP 1 — PRESERVE / characterization of check_bb_on_background() (no store)
# ===========================================================================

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


def test_characterize_no_store_is_pure_motioness_path():
    """AC-008 / REQ-006: with NO store, the function behaves exactly as the
    pre-SPEC motioness-only code — a high-motioness box is kept as type 0 and no
    geometric bookkeeping happens. (Store defaults to None.)"""
    args = _Args()
    h, w = 120, 160
    fgbg = _FakeFgbg(h, w, motion_level=10)  # > background_thresh1 -> type 0
    kernel = _identity_kernel()
    boxes = [_box(50, 50)]
    # run many cycles WITHOUT a store: must never suppress (no geometric signal)
    out = None
    for _ in range(6):
        out = pp.check_bb_on_background(
            _make_frame(h, w), boxes, [0.8], [0], False, args, kernel, fgbg
        )
    nb, nc, ncl, types, motionesses = out
    assert len(nb) == 1, "no store -> pure motioness path, box kept"
    assert types[0] == 0, "high motioness -> type 0 object, unchanged"


def test_ac007_gate_disabled_is_pure_motioness_path():
    """AC-007 / REQ-006: with a store supplied but the gate DISABLED, the
    function behaves identically to the gate being absent (no suppression)."""
    args = _Args(stationary_gate_enable=False, stationary_streak_threshold=1)
    store = pp.StationaryTrackStore()
    out = None
    for _ in range(6):
        out = _run_gate_cycle(store, args, [_box(50, 50)])
    assert len(out[0]) == 1, "gate disabled -> never suppressed, motioness path only"
    assert len(list(store.tracks())) == 0, "gate disabled -> no bookkeeping leak"


# ===========================================================================
# GROUP 2 — GATE specification tests (merged geometric signal)
# ===========================================================================

_HAS_GATE = hasattr(pp, "_stationary_consult") and hasattr(
    pp, "StationaryTrackStore"
)
gate_required = pytest.mark.skipif(
    not _HAS_GATE, reason="merged gate not implemented"
)


@gate_required
def test_filter_stationary_objects_is_retired():
    """v0.3.0: the separate filter_stationary_objects() function is RETIRED —
    it must no longer be a public symbol of the module (merged into
    check_bb_on_background)."""
    assert not hasattr(pp, "filter_stationary_objects"), (
        "filter_stationary_objects() must be retired (merged into check_bb_on_background)"
    )


@gate_required
def test_ac011_one_store_per_camera_and_record_fields():
    """AC-011 (structural): track record carries the required fields."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50)])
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
    _run_gate_cycle(store, args, [_box(50, 50)])
    track_id_before = id(list(store.tracks())[0])
    _run_gate_cycle(store, args, [_box(52, 51)])  # move 3px (< pos_tol 8)
    tracks = list(store.tracks())
    assert len(tracks) == 1, "should match the existing track, not create a new one"
    assert id(tracks[0]) == track_id_before


@gate_required
def test_ac013_in_tolerance_match_increments_streak():
    """AC-013: an in-tolerance re-match increments stationary_streak."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50)])
    s0 = list(store.tracks())[0].stationary_streak
    _run_gate_cycle(store, args, [_box(51, 50)])  # within tol
    s1 = list(store.tracks())[0].stationary_streak
    assert s1 == s0 + 1


@gate_required
def test_ac014_unmatched_detection_creates_new_track_streak_zero():
    """AC-014: a detection matching no track creates a new track at streak 0."""
    args = _Args()
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50)])
    _run_gate_cycle(store, args, [_box(50, 50), _box(130, 100)])
    tracks = list(store.tracks())
    assert len(tracks) == 2
    new = [t for t in tracks if abs(t.centroid[0] - 130) < 5]
    assert len(new) == 1
    assert new[0].stationary_streak == 0


@gate_required
def test_ac002_streak_suppression_below_confidence_override():
    """AC-002 / REQ-014: a geometrically-stationary box whose confidence is
    BELOW the existing override (conf_thresh1_background=0.7) is SUPPRESSED once
    its streak reaches the threshold (routed through the existing conf ladder)."""
    args = _Args(stationary_streak_threshold=3)
    store = pp.StationaryTrackStore()
    suppressed = None
    for _ in range(4):
        # low confidence 0.5 < 0.7 override -> suppressed when stationary
        suppressed = _run_gate_cycle(store, args, [_box(50, 50)], confs=[0.5])
    assert len(suppressed[0]) == 0, "low-conf stationary box suppressed once streak>=threshold"


@gate_required
def test_ac002_field_bug_regression_high_conf_stationary_box_is_KEPT():
    """AC-002 / REQ-025 FIELD-BUG REGRESSION: a confidently-detected, genuinely
    stationary box must be KEPT, not suppressed. A stationary box whose
    confidence is AT OR ABOVE the existing override threshold
    (conf_thresh1_background=0.7) is KEPT as type -1 via the inherited-confidence
    override — the exact field bug the v0.3.0 merge fixes (the old separate gate
    suppressed it with zero confidence consideration)."""
    args = _Args(stationary_streak_threshold=3, conf_thresh1_background=0.7)
    store = pp.StationaryTrackStore()
    out = None
    for _ in range(5):
        # high confidence 0.92 >= 0.7 override -> KEPT despite being stationary
        out = _run_gate_cycle(store, args, [_box(50, 50)], confs=[0.92])
    boxes, confs, clss, types, motionesses = out
    assert len(boxes) == 1, "high-confidence stationary box MUST be kept (field bug fix)"
    assert confs[0] == 0.92
    assert types[0] == -1, "kept via the inherited-confidence override -> type -1"


@gate_required
def test_req025_high_motioness_stationary_box_still_routed_through_conf_ladder():
    """REQ-025: the geometric signal OR's into the background-candidate decision
    regardless of motioness. A box with HIGH motioness (would be type-0 'object'
    on the motioness path alone) that is ALSO geometrically stationary is routed
    through the confidence ladder: low-conf -> suppressed. This is the
    illumination-change robustness case (MOG2 shows false motion under a static
    object)."""
    args = _Args(stationary_streak_threshold=3, conf_thresh1_background=0.7)
    store = pp.StationaryTrackStore()
    out = None
    for _ in range(4):
        # motion_level 50 >> background_thresh1 (5) -> type-0 on motioness alone,
        # but stationary + low conf -> suppressed via the OR'd conf ladder.
        out = _run_gate_cycle(store, args, [_box(50, 50)], confs=[0.4], motion_level=50)
    assert len(out[0]) == 0, "stationary low-conf box suppressed despite high motioness"


@gate_required
def test_ac003_suppression_is_logged(caplog):
    """AC-003: every suppression emits an INFO log with camera key + box coords."""
    args = _Args(stationary_streak_threshold=2)
    store = pp.StationaryTrackStore()
    with caplog.at_level(logging.INFO, logger=pp.logger.name):
        out = None
        for _ in range(3):
            out = _run_gate_cycle(store, args, [_box(50, 50)], confs=[0.5])
    assert len(out[0]) == 0  # suppressed
    msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    hit = [m for m in msgs
           if "TEST_CAM" in m and "stationary" in m.lower()
           and ("suppress" in m.lower())]
    assert hit, f"expected a suppression log with camera key + box; got {msgs!r}"


@gate_required
def test_ac004_size_change_resets_streak_on_matched_track():
    """AC-004 / REQ-010: a matched detection whose SIZE delta exceeds tolerance
    resets that track's stationary_streak to 0."""
    args = _Args(stationary_streak_threshold=5, stationary_size_tol=0.15)
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)])
    _run_gate_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)])  # streak grows
    assert list(store.tracks())[0].stationary_streak >= 1
    # same centroid but box grows ~67% in width -> size delta exceeds 0.15
    _run_gate_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)])
    t = list(store.tracks())[0]
    assert t.stationary_streak == 0


@gate_required
def test_ac004_position_jump_not_suppressed():
    """AC-004 (position path): a detection that jumps beyond the match radius
    becomes a NEW track at streak 0, so it is NOT suppressed."""
    args = _Args(stationary_streak_threshold=3, stationary_max_misses=5)
    store = pp.StationaryTrackStore()
    for _ in range(3):
        _run_gate_cycle(store, args, [_box(50, 50)], confs=[0.5])
    # jump 40px (> pos_tol 8): a new track at (90,50), streak 0
    out = _run_gate_cycle(store, args, [_box(90, 50)], confs=[0.5])
    assert len(out[0]) == 1, "jumped detection (fresh track, streak 0) not suppressed"
    jumped = [t for t in store.tracks() if abs(t.centroid[0] - 90) < 5]
    assert len(jumped) == 1 and jumped[0].stationary_streak == 0


@gate_required
def test_ac005_flicker_tolerance_does_not_reset_streak():
    """AC-005 / REQ-016: transient misses (K < max_misses) keep streak + track."""
    args = _Args(stationary_streak_threshold=10, stationary_max_misses=5)
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50)])
    _run_gate_cycle(store, args, [_box(50, 50)])
    streak_before = list(store.tracks())[0].stationary_streak
    assert streak_before >= 1
    # 2 unmatched cycles (flicker), K=2 < max_misses=5
    _run_gate_cycle(store, args, [])
    _run_gate_cycle(store, args, [])
    tracks = list(store.tracks())
    assert len(tracks) == 1, "track must survive transient flicker"
    assert tracks[0].stationary_streak == streak_before, "streak must NOT reset on flicker"
    _run_gate_cycle(store, args, [_box(50, 50)])
    assert list(store.tracks())[0].stationary_streak == streak_before + 1


@gate_required
def test_ac006_track_eviction_at_max_misses():
    """AC-006: a track unmatched for max_misses consecutive cycles is dropped."""
    args = _Args(stationary_max_misses=3)
    store = pp.StationaryTrackStore()
    _run_gate_cycle(store, args, [_box(50, 50)])
    assert len(list(store.tracks())) == 1
    for _ in range(3):  # max_misses consecutive misses
        _run_gate_cycle(store, args, [])
    assert len(list(store.tracks())) == 0, "track should be evicted at max_misses"


@gate_required
def test_ac008_no_new_confidence_key_and_motioness_path_unchanged():
    """AC-008 / REQ-001 (reuse-not-reimplement): the merged gate introduces no
    new confidence-threshold config key and no second, parallel confidence
    check. It reuses conf_thresh1_background / conf_thresh2_background only."""
    with open(_PP_PATH) as f:
        src = f.read()
    # no new conf_thresh*-style config key beyond the two existing ones
    import re
    conf_keys = set(re.findall(r"args\.(conf_thresh\w*)", src))
    assert conf_keys <= {"conf_thresh1_background", "conf_thresh2_background"}, (
        f"unexpected new confidence config key(s): "
        f"{conf_keys - {'conf_thresh1_background', 'conf_thresh2_background'}}"
    )
    # the merged gate must NOT introduce a gate-local confidence tolerance key
    assert "stationary_conf" not in src, "no gate-local confidence key allowed"
    # motioness is still computed exactly as before (the MOG2/fgmask path)
    assert "motioness = sum_ROI[0]/ROI.size" in src, "motioness computation unchanged"


@gate_required
def test_ac009_pixel_free_geometric_code():
    """AC-009 / REQ-001: the NEW geometric bookkeeping (_stationary_consult and
    its geometric helpers) uses NO pixel / fgmask / fgbg / ROI reference —
    geometry only. (check_bb_on_background's pre-existing motioness path is NOT
    the new geometric code; the capture layer's whole-frame image I/O is not a
    gating signal and is excluded.)"""
    import ast
    with open(_PP_PATH) as f:
        tree = ast.parse(f.read())
    geo_names = {
        "_stationary_consult", "_centroid_of", "_size_of", "_iou",
        "_within_pos_tol", "_within_size_tol",
    }
    # banned identifiers in the NEW geometric code (pixel/MOG2 references).
    # Checked against AST Name/Attribute identifiers only, so mentions of these
    # words inside docstrings/comments (e.g. "uses no fgmask") are excluded.
    banned_ids = {"fgmask", "fgbg", "sum_ROI", "sumElems", "morphologyEx", "ROI"}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in geo_names:
            for sub in ast.walk(node):
                ident = getattr(sub, "id", None) or getattr(sub, "attr", None)
                if ident is not None:
                    assert ident not in banned_ids, (
                        f"{node.name} must be pixel-free but references {ident!r}"
                    )


@gate_required
def test_ac015_output_list_length_index_consistency_after_suppression():
    """AC-015: all five parallel lists stay equal-length + index-aligned after a
    merged-loop suppression (the stationary box is simply not appended)."""
    args = _Args(stationary_streak_threshold=3)
    store = pp.StationaryTrackStore()
    out = None
    moving_cx = 120
    for _ in range(4):
        moving_cx += 20  # keep this one moving so it is never suppressed
        boxes = [_box(50, 50), _box(moving_cx % 150 + 5, 90)]
        # stationary box low-conf (suppressed); moving box is kept
        confs = [0.5, 0.77]
        clss = [0, 1]
        out = _run_gate_cycle(store, args, boxes, confs=confs, clss=clss)
    boxes, confs, clss, types, motionesses = out
    n = len(boxes)
    assert len(confs) == n
    assert len(clss) == n
    assert len(types) == n
    assert len(motionesses) == n
    # the stationary box (50,50) was suppressed; the surviving box keeps its
    # originally-paired conf/cls.
    assert n == 1
    assert confs[0] == 0.77
    assert clss[0] == 1


# ===========================================================================
# GROUP 3 — v0.2.0 dataset-mining capture layer + v0.3.0 filename outcome
#   REQ-017..024 / AC-017..AC-026 (AC-016 permanently retired)
# ===========================================================================

_HAS_CAPTURE = hasattr(pp, "resolve_capture_dir") and hasattr(
    pp, "write_stationary_capture_annotation"
)
capture_required = pytest.mark.skipif(
    not _HAS_CAPTURE, reason="capture layer not implemented"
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


def _run_capture_cycle(store, args, boxes, img, confs=None, clss=None,
                       h=120, w=160, motion_level=10):
    """One merged cycle with the capture layer active (img supplied)."""
    n = len(boxes)
    confs = confs if confs is not None else [0.8] * n
    clss = clss if clss is not None else [0] * n
    fgbg = _FakeFgbg(h, w, motion_level)
    kernel = _identity_kernel()
    return pp.check_bb_on_background(
        img, boxes, confs, clss, False, args, kernel, fgbg, store=store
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
    img = _make_frame(fill=90)
    out = None
    for _ in range(4):  # enough to suppress (low conf)
        out = _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.5])
    assert len(out[0]) == 0  # gate still suppresses
    for kind in ("near_stationary_bb", "stationary_bb"):
        d = os.path.join(str(tmp_path), kind)
        assert not (os.path.isdir(d) and os.listdir(d)), f"{kind} must be empty"


@capture_required
def test_ac018_capture_inert_when_no_frame(tmp_path):
    """AC-018 (frame path): capture enabled but img=None writes nothing."""
    args = _capture_args(tmp_path, stationary_streak_threshold=2)
    store = pp.StationaryTrackStore()
    # _run_gate_cycle passes a frame but the capture save uses img from the
    # merged call; to test the no-frame path we drive check_bb_on_background
    # with a valid frame yet capture disabled-by-no-img is not reachable via the
    # merged loop (img is always present). Instead assert the consult helper's
    # no-frame normalization directly: capture_enabled becomes False.
    h, w = 120, 160
    fgbg = _FakeFgbg(h, w, 10)
    kernel = _identity_kernel()
    # img=None at the consult layer -> capture inert (no dirs created)
    for _ in range(4):
        pp._stationary_consult([_box(50, 50)], [0], store, args, "TEST_CAM",
                               img=None, confs=[0.5])
    for kind in ("near_stationary_bb", "stationary_bb"):
        d = os.path.join(str(tmp_path), kind)
        assert not (os.path.isdir(d) and os.listdir(d))


# --- AC-019 — full-threshold save trigger (filtered pre-label) ---

@capture_required
def test_ac019_full_threshold_saves_filtered(tmp_path):
    """AC-019: streak reaching the full threshold saves a filtered pre-label."""
    args = _capture_args(tmp_path, stationary_streak_threshold=3,
                         stationary_capture_near_miss_fraction=0.9)
    store = pp.StationaryTrackStore()
    img = _make_frame(fill=90)
    for _ in range(4):
        _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.5])
    filtered = os.path.join(str(tmp_path), "stationary_bb")
    jpgs = [f for f in os.listdir(filtered) if f.endswith(".jpg")]
    txts = [f for f in os.listdir(filtered) if f.endswith(".txt")]
    assert len(jpgs) == 1 and len(txts) == 1, "exactly one filtered pre-label"


# --- AC-020 — near-miss-fraction save trigger (near-miss pre-label) ---

@capture_required
def test_ac020_near_miss_fraction_saves_near_miss(tmp_path):
    """AC-020: streak reaching ceil(fraction*threshold) saves a near-miss."""
    args = _capture_args(tmp_path, stationary_streak_threshold=5,
                         stationary_capture_near_miss_fraction=0.8)
    store = pp.StationaryTrackStore()
    img = _make_frame(fill=90)
    for _ in range(5):
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    near = os.path.join(str(tmp_path), "near_stationary_bb")
    filtered = os.path.join(str(tmp_path), "stationary_bb")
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
    img = _make_frame(fill=90)
    for _ in range(8):
        _run_capture_cycle(store, args, [_box(50, 50)], img)
    near = [f for f in os.listdir(os.path.join(str(tmp_path), "near_stationary_bb"))
            if f.endswith(".jpg")]
    filtered = [f for f in os.listdir(os.path.join(str(tmp_path), "stationary_bb"))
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
    img = _make_frame(fill=90)
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50, half_w=15, half_h=20)], img)
    t = list(store.tracks())[0]
    assert t.near_miss_saved and t.filtered_saved
    first_filtered = len([f for f in os.listdir(
        os.path.join(str(tmp_path), "stationary_bb")) if f.endswith(".jpg")])
    _run_capture_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)], img)
    t = list(store.tracks())[0]
    assert t.stationary_streak == 0
    assert t.near_miss_saved is False and t.filtered_saved is False
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50, half_w=25, half_h=20)], img)
    second_filtered = len([f for f in os.listdir(
        os.path.join(str(tmp_path), "stationary_bb")) if f.endswith(".jpg")])
    assert second_filtered > first_filtered, "fresh capture after re-stabilise"


# --- AC-024 (M10) — filename-outcome suffix: _removed vs _kept on filtered ---

@capture_required
def test_m10_filtered_filename_removed_suffix_for_low_conf(tmp_path):
    """REQ-022 v0.3.0 / AC-024: a filtered capture whose box the confidence
    ladder SUPPRESSED (conf below conf_thresh1_background) carries a '_removed'
    suffix in the filename. The YOLO .txt label stays the real class id."""
    args = _capture_args(tmp_path, stationary_streak_threshold=3,
                         stationary_capture_near_miss_fraction=0.9,
                         conf_thresh1_background=0.7)
    store = pp.StationaryTrackStore()
    img = _make_frame(fill=90)
    for _ in range(4):
        _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.5], clss=[7])
    filtered = os.path.join(str(tmp_path), "stationary_bb")
    jpgs = [f for f in os.listdir(filtered) if f.endswith(".jpg")]
    assert len(jpgs) == 1
    assert jpgs[0].endswith("_removed.jpg"), f"expected _removed suffix, got {jpgs[0]}"
    # paired .txt has the same stem and the REAL class id (7) as its label
    stem = jpgs[0][:-4]
    txt = os.path.join(filtered, f"{stem}.txt")
    assert os.path.isfile(txt)
    assert txt.endswith("_removed.txt")
    label = open(txt).read().strip().split()[0]
    assert label == "7", "label field stays the real detected class id (not outcome)"


@capture_required
def test_m10_filtered_filename_kept_suffix_for_high_conf(tmp_path):
    """REQ-022 v0.3.0 / AC-024: a filtered capture whose box the confidence
    ladder KEPT (conf at/above conf_thresh1_background) carries a '_kept'
    suffix, so a reviewer distinguishes the two outcomes from the filename."""
    args = _capture_args(tmp_path, stationary_streak_threshold=3,
                         stationary_capture_near_miss_fraction=0.9,
                         conf_thresh1_background=0.7)
    store = pp.StationaryTrackStore()
    img = _make_frame(fill=90)
    out = None
    for _ in range(4):
        out = _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.92], clss=[7])
    # high-conf stationary box is KEPT by the gate
    assert len(out[0]) == 1
    filtered = os.path.join(str(tmp_path), "stationary_bb")
    jpgs = [f for f in os.listdir(filtered) if f.endswith(".jpg")]
    assert len(jpgs) == 1
    assert jpgs[0].endswith("_kept.jpg"), f"expected _kept suffix, got {jpgs[0]}"


@capture_required
def test_m10_near_miss_filename_has_no_outcome_suffix(tmp_path):
    """REQ-022 v0.3.0: a near-miss capture carries NO outcome suffix (the streak
    has not reached the suppression threshold, so there is no outcome)."""
    args = _capture_args(tmp_path, stationary_streak_threshold=5,
                         stationary_capture_near_miss_fraction=0.8)
    store = pp.StationaryTrackStore()
    img = _make_frame(fill=90)
    for _ in range(5):  # reaches near-miss (streak 4) but not filtered (5)
        _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.5])
    near = os.path.join(str(tmp_path), "near_stationary_bb")
    jpgs = [f for f in os.listdir(near) if f.endswith(".jpg")]
    assert len(jpgs) == 1
    assert not jpgs[0].endswith("_removed.jpg")
    assert not jpgs[0].endswith("_kept.jpg")


# --- AC-023 — dedicated annotation writer; make_yolo_annotation_file byte-identical ---

_YOLO_INFERENCE_PATH = os.path.join(_HERE, "utils", "yolo_inference.py")


@capture_required
def test_ac023_dedicated_writer_uses_real_class_label(tmp_path):
    """AC-023: the dedicated writer emits the REAL class id as the YOLO label."""
    out = tmp_path / "ann.txt"
    boxes = [[10, 20, 50, 80]]
    clss = [5]
    pp.write_stationary_capture_annotation(str(out), boxes, clss, 160, 120)
    line = out.read_text().strip().split()
    assert line[0] == "5", "label must be the real class id, not a status code"
    assert 0.0 <= float(line[1]) <= 1.0
    assert 0.0 <= float(line[2]) <= 1.0


@capture_required
def test_ac023_existing_writer_not_imported_or_modified():
    """AC-023: make_yolo_annotation_file stays byte-identical and the capture
    layer does not call it."""
    with open(_YOLO_INFERENCE_PATH) as f:
        yolo_src = f.read()
    assert "def make_yolo_annotation_file(" in yolo_src
    assert "if type == 1 or type == 2 or type == 3:" in yolo_src
    assert not hasattr(pp, "make_yolo_annotation_file"), (
        "capture layer must NOT import/bind make_yolo_annotation_file"
    )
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
    img = _make_frame(fill=90)
    for _ in range(3):
        _run_capture_cycle(store, args, [_box(50, 50)], img, confs=[0.5])
    filtered = os.path.join(str(tmp_path), "stationary_bb")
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
    assert "<script" not in src.lower(), "no client-side JavaScript in viewer"


@capture_required
def test_ac026_viewer_read_only_wrt_runtime_and_config():
    """AC-026: the viewer routes only READ the capture dir -- they never write
    frames, mutate track stores, or touch default.json (source-inspection)."""
    with open(_DETECTION_PATH) as f:
        src = f.read()
    start = src.index('@app.route("/stationary_audit")')
    end = src.index("PKG_NAME = Path(__file__).parent.name")
    viewer = src[start:end]
    for banned in ("cv2.imwrite", "os.remove", "os.makedirs", 'open(txt_path, "w"',
                   "StationaryTrackStore", "default.json", ".add(", "store."):
        assert banned not in viewer, f"viewer must not perform: {banned}"
    assert 'open(txt_path, "r")' in viewer, "annotation .txt is opened read-only"
    assert "cv2.imread(" in viewer and "os.listdir(" in viewer


# --- raw-image download route (small additive fix, outside the REQ/AC set) ---
#
# A third viewer route /stationary_audit/raw/<kind>/<name> serves the captured
# .jpg UNMODIFIED (no boxes drawn), for downloading the original capture. The
# properties tested behaviorally below: (a) byte-for-byte fidelity to the file
# on disk (no cv2 decode/re-encode), (b) the raw output differs from the
# rendered /view output for the same capture (boxes present in one, absent in
# the other), (c) invalid `kind` is rejected the same 404 way as /view.


def _load_viewer_routes():
    """Exec the ACTUAL viewer route bodies from spacenorm_obj_detection.py into
    an isolated Flask app, stubbing only the heavy package-level dependencies
    (args_global / vis_global / _resolve_audit_dir). This runs the real route
    code -- not a copy -- so the byte-fidelity and raw-vs-rendered assertions
    below exercise the shipped logic, sidestepping the package's import-time
    side effects (which is why the other tests source-inspect instead)."""
    import ast
    import cv2
    from flask import Flask, Response

    with open(_DETECTION_PATH) as f:
        src = f.read()
    tree = ast.parse(src)
    wanted = {"stationary_audit_view", "stationary_audit_raw"}
    funcs = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert {f.name for f in funcs} == wanted, "both viewer route funcs must exist"
    # strip the @app.route decorators -- we register them on our own app
    for f in funcs:
        f.decorator_list = []

    app = Flask(__name__)
    ns = {
        "os": os,
        "html": __import__("html"),
        "cv2": cv2,
        "Response": Response,
        "_CAPTURE_SUBDIRS": pp._CAPTURE_SUBDIRS,
    }
    mod = ast.Module(body=funcs, type_ignores=[])
    exec(compile(mod, _DETECTION_PATH, "exec"), ns)  # noqa: S102 (test-only, trusted src)
    return app, ns


@capture_required
def test_raw_route_source_serves_unmodified_bytes():
    """Source-inspection: the raw route exists, is read-only, and serves the
    file bytes directly (open(..., 'rb').read()) with NO box-drawing."""
    with open(_DETECTION_PATH) as f:
        src = f.read()
    assert '@app.route("/stationary_audit/raw/' in src, "raw route exists"
    start = src.index("def stationary_audit_raw(")
    end = src.index("PKG_NAME = Path(__file__).parent.name")
    raw_route = src[start:end]
    assert 'open(jpg_path, "rb")' in raw_route, "serves raw file bytes directly"
    # raw route must NOT decode/re-encode or draw boxes
    for banned in ("cv2.imread(", "cv2.imencode(", "draw_bboxes(",
                   "cv2.imwrite", "os.remove", 'open(txt_path, "w"'):
        assert banned not in raw_route, f"raw route must not perform: {banned}"
    # listing page links to the raw route
    assert "/stationary_audit/raw/" in src[:start], "listing links to raw route"


@capture_required
def test_raw_route_byte_for_byte_and_differs_from_render(tmp_path):
    """Behavioral: raw route returns the exact on-disk bytes, and that output
    differs from the rendered /view output (which has boxes drawn in)."""
    import cv2
    audit_dir = tmp_path / "audit"
    kind = pp._CAPTURE_SUBDIRS[0]
    sub = audit_dir / kind
    sub.mkdir(parents=True)

    # write a real jpg + a paired .txt with one box so /view draws something
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:] = (30, 60, 90)
    jpg_path = sub / "cap_0001.jpg"
    assert cv2.imwrite(str(jpg_path), img)
    (sub / "cap_0001.txt").write_text("7 0.5 0.5 0.4 0.4\n")
    on_disk = jpg_path.read_bytes()

    app, ns = _load_viewer_routes()

    class _Vis:
        def draw_bboxes(self, img, boxes, confs, clss, types, motionesses):
            # draw an unmistakable marker so the render differs from the raw frame
            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
            return img

    ns["vis_global"] = _Vis()
    ns["_resolve_audit_dir"] = lambda: str(audit_dir)
    app.add_url_rule(
        "/stationary_audit/raw/<kind>/<path:name>",
        "raw", ns["stationary_audit_raw"],
    )
    app.add_url_rule(
        "/stationary_audit/view/<kind>/<path:name>",
        "view", ns["stationary_audit_view"],
    )
    client = app.test_client()

    # (a) raw == exact on-disk bytes
    raw_resp = client.get(f"/stationary_audit/raw/{kind}/cap_0001.jpg")
    assert raw_resp.status_code == 200
    assert raw_resp.mimetype == "image/jpeg"
    assert raw_resp.data == on_disk, "raw route must return byte-for-byte file content"

    # (b) rendered /view differs from raw (boxes drawn -> re-encoded, different bytes)
    view_resp = client.get(f"/stationary_audit/view/{kind}/cap_0001.jpg")
    assert view_resp.status_code == 200
    assert view_resp.data != raw_resp.data, (
        "rendered view (with boxes) must differ from the raw unmodified frame"
    )

    # (c) invalid kind rejected the same 404 way as /view
    bad_raw = client.get("/stationary_audit/raw/bogus/cap_0001.jpg")
    bad_view = client.get("/stationary_audit/view/bogus/cap_0001.jpg")
    assert bad_raw.status_code == 404 == bad_view.status_code
    assert b"unknown capture kind" in bad_raw.data
