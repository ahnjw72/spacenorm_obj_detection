##################################################################
# Utility functions for post-processing YOLOv7 detection results
##################################################################
import datetime
import logging
import os
import cv2
import numpy as np
from math import atan2, ceil

#logger = logging.getLogger('spacenorm_person_detect')
logger = logging.getLogger(__name__)

def make_counterclockwise(vertices):
    n = len(vertices)
    # Calculate the centroid of the polygon
    centroid_x = sum(x for x, y in vertices) / n
    centroid_y = sum(y for x, y in vertices) / n

    # Sort the vertices based on their polar angle with respect to the centroid
    vertices.sort(key=lambda vertex: (atan2(vertex[1] - centroid_y, vertex[0] - centroid_x), vertex))

    return vertices

# def is_point_inside_polygon(x, y, polygon):
def is_point_inside_polygon(xy, polygon):
    x = xy[0]
    y = xy[1]
    num_vertices = len(polygon)
    if num_vertices < 3:
        return False

    odd_nodes = False
    j = num_vertices - 1

    for i in range(num_vertices):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        if yi < y and yj >= y or yj < y and yi >= y:
            if xi + (y - yi) / (yj - yi) * (xj - xi) < x:
                odd_nodes = not odd_nodes

        j = i

    return odd_nodes

# roi : {'img_w': 1920, 'img_h': 1080, 'vertices': [[[38, 528], [391, 491], [159, 1062], [521, 1041]], [[77, 500], [111, 40], [160, 1000], [900, 1050]]]}
# boxes (list of xyxy):  [[566, 37, 600, 62], [710, 48, 787, 155]]

def _normalized_roi_polygons(roi):
    """Return roi['vertices'] normalized to 0..1 ratio coordinates.

    When roi['vertices_sorted'] is falsy/absent, each polygon is passed
    through make_counterclockwise() first (legacy un-sorted vertices).
    """
    vertices_roi = roi['vertices']
    img_w_roi = roi['img_w']
    img_h_roi = roi['img_h']
    vertices_sorted = roi.get('vertices_sorted', 0)

    normalized_polygons = []
    for polygon in vertices_roi:
        if vertices_sorted == 0:
            normalized_polygon = make_counterclockwise([[x/img_w_roi, y/img_h_roi] for x, y in polygon])
        else:
            normalized_polygon = [[x/img_w_roi, y/img_h_roi] for x, y in polygon]
        normalized_polygons.append(normalized_polygon)

    return normalized_polygons


def draw_roi_overlay(img, roi):
    """Return a copy of img with the ROI polygon(s) drawn in red.

    Used to write a sample image for each sensor so the ROI borderline can
    be checked by a human after a dynamic config init/renewal.
    """
    output_img = img.copy()
    img_w_output_img = img.shape[1]
    img_h_output_img = img.shape[0]

    for normalized_polygon in _normalized_roi_polygons(roi):
        polygon_in_img = [[int(x*img_w_output_img), int(y*img_h_output_img)] for x, y in normalized_polygon]
        polygon_pts = np.array(polygon_in_img, np.int32)
        polygon_pts = polygon_pts.reshape((-1, 1, 2))
        cv2.polylines(output_img, [polygon_pts], isClosed=True, color=(0, 0, 255), thickness=2)

    return output_img


temp_img_count = 0
def remove_outside_ROI(boxes, confs, clss, imgsz, roi, img, key, save_result=False):
    
    global temp_img_count
    max_img_count = 1000

    if save_result and (temp_img_count < max_img_count):
        img_filepath = f"./temp/{key}_{datetime.datetime.now()}.jpg"
        output_img = img.copy()
        # img_w_output_img = img.shape[1]
        # img_h_output_img = img.shape[0]

        for box in boxes:
            x1, y1, x2, y2 = box
            cv2.rectangle(output_img, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=2) # by default, each box is colored BLUE

    img_w_output_img = img.shape[1]
    img_h_output_img = img.shape[0]
    normalized_boxes = [[x1/img_w_output_img, y1/img_h_output_img, x2/img_w_output_img, y2/img_h_output_img] for x1, y1, x2, y2 in boxes]
    center_boxes = [[(x1+x2)/2, (y1+y2)/2] for x1, y1, x2, y2 in normalized_boxes]
    
    # assert(vertices_roi == 1) # due to uncertain behavior of make_counterclockwise(), we only support coordinates with sorted order (counterclockwise) now.

    new_boxes = []
    new_confs = []
    new_clss = []
    for normalized_polygon in _normalized_roi_polygons(roi): # a polygon (= a list of normalized xy coordinates)

        if save_result and (temp_img_count < max_img_count):
            polygon_in_img = [[int(x*img_w_output_img), int(y*img_h_output_img)] for x,y in normalized_polygon]
            polygon_pts = np.array(polygon_in_img, np.int32)
            polygon_pts = polygon_pts.reshape((-1, 1, 2))
            cv2.polylines(output_img, [polygon_pts], isClosed=True, color=(0, 0, 255), thickness=2)

        for i, center_box in enumerate(center_boxes):
            # if is_point_inside_polygon(center_box[0], center_box[1], normalized_polygon):
            if is_point_inside_polygon((center_box[0], center_box[1]), normalized_polygon):
                new_boxes.append(boxes[i])
                new_confs.append(confs[i])
                new_clss.append(clss[i])

                if save_result and (temp_img_count < max_img_count):
                    x1, y1, x2, y2 = boxes[i]
                    cv2.rectangle(output_img, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2) # the box whose center is inside the polygon becomes GREEN

    if (len(new_boxes) > 0) and save_result and (temp_img_count < max_img_count): # first 50 images are saved for further inspection
        cv2.imwrite(img_filepath, output_img)
        logger.info(f"{img_filepath} is written")
        temp_img_count += 1

    return new_boxes, new_confs, new_clss

# In case of car detection, only the classes of 2: 'car', 3: 'motorbike', 5: 'bus', 7: 'truck' are remained.
# FIXME: This routine is unnecessary if the model only detects the objects in the above four categories. 
#        On how to 'cut-out' the output of the model for the computation efficiency, refer to the following chat:
#        https://chat.openai.com/share/853c6203-8be8-4c44-9c72-0e1f8259f308
#        (CAUTION: The 'cut-out' method introduced in the above chat is not verified.)        
def select_car_related_results(boxes, confs, clss): # ex. of clss : [tensor(56., device='cuda:0'), tensor(53., device='cuda:0')]
    new_boxes = []
    new_confs = []
    new_clss = []
    for i, tensor in enumerate(clss):
        if tensor.item() in [2., 3., 5., 7.]:
            new_boxes.append(boxes[i])
            new_confs.append(confs[i])
            new_clss.append(clss[i])

    return new_boxes, new_confs, new_clss

def filter_only_person(vis, boxes, confs, clss, img, key, save_result=False):
    new_boxes = []
    new_confs = []
    new_clss = []
    temp_types = []
    temp_motionesses = []
    other_than_person = False
    # logger.info(f"[{key}] filter out non-person objec(s)")
    for i, tensor in enumerate(clss):
        if tensor.item() == 0: # person class
            new_boxes.append(boxes[i])
            new_confs.append(confs[i])
            new_clss.append(clss[i])
        else:
            other_than_person = True
            logger.info(f"[{key}] non-person object detected with class = {clss[i]}")

        if save_result:
            temp_types.append(1)
            temp_motionesses.append(-1)
            
    if other_than_person and save_result:
        img_filepath = f"./logs/temp/{key}_{datetime.datetime.now()}_non_person.jpg"
        img_for_investigation = vis.draw_bboxes(img, boxes, confs, clss, temp_types, temp_motionesses)
        cv2.imwrite(img_filepath, img_for_investigation)
        logger.info(f"[{key}] non-person object(s) detected and saved the image : {img_filepath}")
        
    return new_boxes, new_confs, new_clss

# min_ratio_in_percent : minimum area ratio(in %) of bounding box to image area
def filter_small_objects(key, boxes, confs, clss, min_ratio_in_percent, img_shape):
    new_boxes = []
    new_confs = []
    new_clss = []
    img_h, img_w = img_shape
    img_area = img_w * img_h

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        box_w = x2 - x1
        box_h = y2 - y1
        area_ratio_in_precent = (box_w*box_h / img_area) * 100.0
        if area_ratio_in_precent < min_ratio_in_percent:
            logger.info(f"[{key}] box area ratio {area_ratio_in_precent:.2f}% is smaller than min_ratio {min_ratio_in_percent:.2f}% -> remove this box")
            continue
        else:
            new_boxes.append(boxes[i])
            new_confs.append(confs[i])
            new_clss.append(clss[i])
               
    return new_boxes, new_confs, new_clss

def check_bb_on_background(img, boxes, confs, clss, remove_member, args, kernel, fgbg, store=None):
    fgmask = fgbg.apply(img)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    #cv2.imshow('fgmask', fgmask)

    CONF_THRESH1_BACKGROUND = args.conf_thresh1_background
    CONF_THRESH2_BACKGROUND = args.conf_thresh2_background
    # check the order of threshold values
    thresholds = [CONF_THRESH1_BACKGROUND, CONF_THRESH2_BACKGROUND]
    assert(sorted(thresholds) == thresholds)

    BACKGROUND_THRESH1 = args.background_thresh1
    BACKGROUND_THRESH2 = args.background_thresh2
    BACKGROUND_THRESH3 = args.background_thresh3
    # check the order of threshold values
    thresholds = [BACKGROUND_THRESH3, BACKGROUND_THRESH2, BACKGROUND_THRESH1]
    assert(sorted(thresholds) == thresholds)

    key = args.spacenorm_device_key

    #logger.info("START: check_bb_on_background()------------------------------")

    # --- SPEC-STATIONARY-GATE-001 v0.3.0 merged geometric consultation ---
    # The geometric stationary bookkeeping (formerly the separate
    # filter_stationary_objects() gate) is now MERGED INTO this per-box loop
    # (REQ-005). _stationary_consult() runs the greedy match / streak / miss /
    # evict state machine (REQ-008..013) using ONLY bbox geometry (centroid +
    # size -- no pixel values, REQ-001), returns per-box flags, and handles the
    # v0.2.0 capture layer (REQ-017..022). It is fully inert (returns "no box is
    # stationary") when the gate is disabled or no store is supplied, so the
    # motioness/MOG2 path below is byte-identical in behaviour in that case
    # (REQ-006, AC-007/AC-008). See _stationary_consult() for the full contract.
    stationary_flags, stationary_tracks = _stationary_consult(
        boxes, clss, store, args, key, img, confs
    )

    new_boxes = []
    new_confs = []
    new_clss = []
    types = [] # 1 or 2 or 3 means background, -1 or -2 means static person, otherwise (0) normal person
    motionesses = []
    for idx, (bb, cf, cl) in enumerate(zip(boxes, confs, clss)):
        # x_min, y_min, x_max, y_max = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
        x_min, y_min, x_max, y_max = bb[0], bb[1], bb[2], bb[3]
        # print(f"x_min = {x_min}, y_min = {y_min}, x_max = {x_max}, y_max = {y_max}")

        # check if this box is on background (ahnjw,2020.10.12)
        ROI = fgmask[y_min:y_max, x_min:x_max]
        sum_ROI = cv2.sumElems(ROI)
        motioness = sum_ROI[0]/ROI.size

        #print("sum_ROI[0]/ROI.size = {}".format(sum_ROI[0]/ROI.size))
        #print("background = {}, cf = {}".format(sum_ROI[0]/ROI.size, cf))
        # logger.info("[{}] motioness = {}, cf = {}".format(key,sum_ROI[0]/ROI.size, cf))
        logger.info(f"[{key}] motioness = {motioness:.2f}, cf = {cf:.2f}")

        # REQ-025 field-bug fix: OR the geometric-stationary signal into the
        # background-candidate determination. A box whose stationary_streak has
        # reached the threshold is routed through the EXISTING confidence ladder
        # (the same args.conf_thresh1_background type -1 branch used for the
        # low-motioness path), so a geometrically-stationary HIGH-confidence box
        # is KEPT as type -1 via the inherited-confidence override, while a
        # stationary box below the override is suppressed (and logged, REQ-015).
        # No new confidence-threshold config key; the compensation is inherited
        # by reuse of this ladder, NOT reimplemented (REQ-001, AC-008).
        is_stationary = stationary_flags[idx]
        if is_stationary and (motioness >= BACKGROUND_THRESH3):
            # The box is geometrically stationary. Route it through the existing
            # primary confidence ladder (CONF_THRESH1_BACKGROUND / type 1 / -1),
            # regardless of which motioness branch it would otherwise take, so
            # the stationary signal OR's into the background-candidate decision
            # (REQ-014, REQ-025). A box already classified type-3 background by
            # motioness (motioness < BACKGROUND_THRESH3) is left on its existing
            # path -- it is already suppressed/kept by the motioness ladder and
            # needs no geometric override.
            if cf < CONF_THRESH1_BACKGROUND:
                logger.info(f"[{key}] Type 1 (stationary): background")
                # REQ-015 / AC-003: never silently drop a geometrically-stationary
                # detection -- log every suppression at INFO with the camera key
                # and the gated box coordinates, mirroring the type-logging style.
                logger.info(
                    "[{}] stationary-gate suppress: box={} (stationary_streak>=threshold, conf={} < {})".format(
                        key, bb, cf, CONF_THRESH1_BACKGROUND
                    )
                )
            else:
                logger.info("[{}] Type -1 (stationary): keep a geometrically-stationary bb since its confidence = {} (>= {})".format(key, cf, CONF_THRESH1_BACKGROUND))
                new_boxes.append(bb)
                new_confs.append(cf)
                new_clss.append(cl)
                types.append(-1) # kept as static person via the inherited-confidence override
                motionesses.append(motioness)
            continue

        if (motioness < BACKGROUND_THRESH3): # this ROI is background
            logger.info(f"[{key}] Type 3: background")
            if remove_member == False:
                # print("background type 3(conf = {})--{}".format(cf, bb))
                logger.info("[{}] background type 2(conf = {})--{}".format(key, cf, bb))
                new_boxes.append(bb)
                new_confs.append(cf)
                new_clss.append(cl)
                types.append(3) # mark a bb as background type 3
                motionesses.append(motioness)
            else:
                #print("remove a background type 2 bb(conf = {})--{}".format(cf, bb))
                logger.info("[{}] remove a background type 3 bb(conf = {})--{}".format(key,cf, bb))

        elif (motioness > BACKGROUND_THRESH1): # this ROI is not background
            logger.info(f"[{key}] Type 0: object (conf = {cf})")
            new_boxes.append(bb)
            new_confs.append(cf)
            new_clss.append(cl)
            types.append(0)
            motionesses.append(motioness)

        elif (motioness < BACKGROUND_THRESH2):
            #print("background = {}, cf = {}".format(sum_ROI[0]/ROI.size, cf))
            #print("Type 2 or -2")
            #logger.info("Type 2 or -2")
            if cf < CONF_THRESH2_BACKGROUND:
                logger.info(f"[{key}] Type 2: background")
                if remove_member == False:
                    # print("background type 2(conf = {})--{}".format(cf, bb))
                    logger.info("[{}] background type 2(conf = {})--{}".format(key, cf, bb))
                    new_boxes.append(bb)
                    new_confs.append(cf)
                    new_clss.append(cl)
                    types.append(2) # mark a bb as background type 2
                    motionesses.append(motioness)
                else:
                    #print("remove a background type 2 bb(conf = {})--{}".format(cf, bb))
                    logger.info("[{}] remove a background type 2 bb(conf = {})--{}".format(key, cf, bb))
            else:
                #print("Type -2: do not remove a bb since its confidence = {} (> {})".format(cf, CONF_THRESH2_BACKGROUND))
                logger.info("[{}] Type -2: do not remove a bb since its confidence = {} (> {})".format(key, cf, CONF_THRESH2_BACKGROUND))
                new_boxes.append(bb)
                new_confs.append(cf)
                new_clss.append(cl)
                types.append(-2)
                motionesses.append(motioness)

        else:
            if cf < CONF_THRESH1_BACKGROUND:
                logger.info(f"[{key}] Type 1: background")
                if remove_member == False:
                    # print("background type 1(conf = {})--{}".format(cf, bb))
                    logger.info("[{}] background type 1(conf = {})--{}".format(key, cf, bb))
                    new_boxes.append(bb)
                    new_confs.append(cf) # mark a bb as pseudo background
                    new_clss.append(cl)
                    types.append(1) # mark a bb as background type 1
                    motionesses.append(motioness)
                else:
                    #print("remove a background type 1 bb(conf = {})--{}".format(cf, bb))
                    logger.info("[{}] remove a background type 1 bb(conf = {})--{}".format(key, cf, bb))
            else:
                #print("Type -1: do not remove a bb since its confidence = {} (> {})".format(cf, CONF_THRESH1_BACKGROUND))
                logger.info("[{}] Type -1: do not remove a bb since its confidence = {} (> {})".format(key, cf, CONF_THRESH1_BACKGROUND))
                new_boxes.append(bb)
                new_confs.append(cf)
                new_clss.append(cl)
                types.append(-1) # mark a bb as person even its motion value is low
                motionesses.append(motioness)

    #logger.info("END: check_bb_on_background()------------------------------\n")

    return new_boxes, new_confs, new_clss, types, motionesses


# ---------------------------------------------------------------------------
# SPEC-STATIONARY-GATE-001 — geometric stationary-object suppression (MERGED).
#
# A runtime, purely-geometric stationary signal MERGED INTO the per-box loop of
# check_bb_on_background() (v0.3.0). For each candidate box, _stationary_consult()
# runs a track state machine that raises a geometric-stationary signal when the
# box's geometry (centroid + size) stays within tolerance across a configured
# number of consecutive detection cycles. It uses ZERO pixel values -- only
# bounding-box geometry -- so it is robust to the illumination-change and
# idle-hard-negative failure modes that defeat the MOG2 motioness filter above.
#
# The signal is OR'd into check_bb_on_background()'s background-candidate
# determination and routed through its EXISTING confidence ladder (REQ-025): a
# geometrically-stationary HIGH-confidence box is KEPT via the inherited
# type -1 override, while a stationary box below the override is suppressed.
# The formerly-separate filter_stationary_objects() gate is RETIRED -- its track
# bookkeeping is absorbed into _stationary_consult(). The motioness/MOG2 path of
# check_bb_on_background() is unchanged in behaviour; only the OR-consultation is
# added alongside it.
# ---------------------------------------------------------------------------

# @MX:ANCHOR: [AUTO] StationaryTrack -- per-detection geometric track record (REQ-004); one per live detection, held by StationaryTrackStore.
# @MX:REASON: fan_in >= 3 -- created/read by _stationary_consult, asserted by the AC-011..AC-015 tests, and referenced at the spacenorm_obj_detection.py call site.
class StationaryTrack:
    """One geometric track: a box the gate is watching across cycles (REQ-004).

    v0.2.0 adds two independent one-shot capture flags (REQ-019):
    ``near_miss_saved`` and ``filtered_saved``. Each is set when the capture
    layer saves the corresponding class of pre-label for this track, and both
    are reset to False whenever the gate resets ``stationary_streak`` to 0
    (REQ-010 reset path), so the track can be captured afresh after it moves
    and re-stabilises.
    """

    __slots__ = (
        "bbox", "centroid", "size", "stationary_streak", "miss_count",
        "near_miss_saved", "filtered_saved",
    )

    def __init__(self, bbox, centroid, size):
        self.bbox = bbox                      # last matched xyxy box
        self.centroid = centroid              # (cx, cy)
        self.size = size                      # (w, h)
        self.stationary_streak = 0            # consecutive in-tolerance cycles
        self.miss_count = 0                   # consecutive unmatched cycles
        self.near_miss_saved = False          # one-shot near-miss capture flag (REQ-019)
        self.filtered_saved = False           # one-shot filtered capture flag (REQ-019)


class StationaryTrackStore:
    """Per-camera track store (REQ-003).

    Instantiated once per detector thread (same lifecycle as the MOG2
    ``kernel`` / ``fgbg`` objects) and reused every cycle -- NEVER recreated
    per cycle. Holds exactly the set of tracks the gate is currently watching
    for one camera.
    """

    __slots__ = ("_tracks", "_last_sweep_ts")

    def __init__(self):
        self._tracks = []
        # last time the lazy retention sweep ran for this store (0 == never);
        # used to rate-limit cleanup so it carries no background thread.
        self._last_sweep_ts = 0.0

    def tracks(self):
        """Return the live tracks (test + introspection hook)."""
        return list(self._tracks)

    def add(self, track):
        self._tracks.append(track)

    def remove(self, track):
        self._tracks.remove(track)


def _centroid_of(bb):
    return ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0)


def _size_of(bb):
    return (float(bb[2] - bb[0]), float(bb[3] - bb[1]))


def _iou(a, b):
    """Intersection-over-union of two xyxy boxes (tie-break only, REQ-008)."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[2], a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _within_pos_tol(c_old, c_new, pos_tol):
    dx = c_new[0] - c_old[0]
    dy = c_new[1] - c_old[1]
    return (dx * dx + dy * dy) <= (pos_tol * pos_tol)


def _within_size_tol(s_old, s_new, size_tol):
    # fractional change in width and height; use the larger of the two so a
    # change in either dimension counts. Guard a degenerate zero-size track.
    def frac(old, new):
        base = old if old > 1e-6 else 1e-6
        return abs(new - base) / base

    return max(frac(s_old[0], s_new[0]), frac(s_old[1], s_new[1])) <= size_tol


# ---------------------------------------------------------------------------
# SPEC-STATIONARY-GATE-001 v0.2.0 — dataset-mining capture layer.
#
# When the gate's geometry marks a box as near-stationary (near-miss) or
# suppresses it (filtered), the capture layer saves the raw frame + a YOLO
# annotation as a cheap, FN/FP-rich pre-label for human review. These are the
# hardest-negative and almost-correct examples, which are exactly the ones
# worth mining. The capture layer is independent of the gate's own enable flag:
# it does nothing unless stationary_capture_enable is set, and produces zero
# side effects when disabled (AC-018). Captured pre-labels are review-only --
# never promoted to ground truth and never auto-ingested (REQ-021).
# ---------------------------------------------------------------------------

# Capture subdirectory names (one per pre-label class).
_CAPTURE_NEAR_MISS_SUBDIR = "near_stationary_bb"
_CAPTURE_FILTERED_SUBDIR = "stationary_bb"
_CAPTURE_SUBDIRS = (_CAPTURE_NEAR_MISS_SUBDIR, _CAPTURE_FILTERED_SUBDIR)

# Env var that overrides the default.json audit directory (REQ-017), so a
# Docker host bind-mount can redirect capture output without a config edit.
_CAPTURE_DIR_ENV_VAR = "SPACENORM_STATIONARY_GATE_AUDIT_DIR"

# Lazy-cleanup cadence: the retention sweep runs at most once per this many
# seconds per store, so cleanup carries no background thread and negligible
# per-cycle cost (REQ-022).
_CAPTURE_SWEEP_MIN_INTERVAL_SEC = 3600.0  # hourly


def resolve_capture_dir(args):
    """Resolve the capture output directory (REQ-017).

    The ``SPACENORM_STATIONARY_GATE_AUDIT_DIR`` environment variable takes
    precedence when present and non-empty; otherwise the ``default.json`` key
    ``stationary_gate_audit_dir`` (exposed as ``args.stationary_gate_audit_dir``)
    is used. No change to ``utils/config_loader.py`` is required -- the key is a
    plain ``"detector"``/``"capture"`` category entry resolved by the existing
    schema flattening.
    """
    env_dir = os.environ.get(_CAPTURE_DIR_ENV_VAR, "")
    if env_dir:
        return env_dir
    return getattr(args, "stationary_gate_audit_dir", "") or "./logs/stationary_audit"


# @MX:ANCHOR: [AUTO] write_stationary_capture_annotation -- dedicated YOLO annotation writer for the v0.2.0 capture layer (REQ-020).
# @MX:REASON: fan_in >= 3 -- called by the capture save path, exercised by the AC-023/024 tests, and the sole annotation writer the capture layer uses (make_yolo_annotation_file is deliberately NOT reused).
def write_stationary_capture_annotation(
    annotation_filepath, boxes, clss, img_width, img_height
):
    """Write a YOLO-format .txt for a captured pre-label (REQ-020).

    DELIBERATELY SEPARATE from utils/yolo_inference.py's
    ``make_yolo_annotation_file()``: that writer encodes a
    ``check_bb_on_background()`` background/person *status code* in the label
    field (a different semantic domain). This writer uses the REAL detected
    class id as the label, i.e. standard YOLO training-annotation semantics,
    which is what a human reviewer and a downstream labeling tool expect. Only
    the box-coordinate normalization math pattern is shared (reimplemented, not
    imported) -- ``make_yolo_annotation_file()`` is never called or modified by
    the capture layer (AC-023).

    YOLO line format: ``<class_id> <x_center> <y_center> <width> <height>``,
    all box values normalized to the image size.
    """
    dw = 1.0 / img_width
    dh = 1.0 / img_height
    with open(annotation_filepath, "w") as annotation_file:
        for bb, cl in zip(boxes, clss):
            x_center = (bb[0] + bb[2]) / 2.0 * dw
            y_center = (bb[1] + bb[3]) / 2.0 * dh
            width = (bb[2] - bb[0]) * dw
            height = (bb[3] - bb[1]) * dh
            # real detected class id as the YOLO label (standard training
            # annotation semantics), not a background/person status code.
            label = int(cl)
            annotation_file.write(
                f"{label} {x_center} {y_center} {width} {height}\n"
            )


def _save_capture_prelabel(capture_dir, subdir, key, img, bb, cl, outcome=None):
    """Save one pre-label: the raw frame (NO boxes drawn) + its paired YOLO
    annotation, under ``<capture_dir>/<subdir>/`` (REQ-021/REQ-022).

    The frame is written exactly as captured -- no overlay -- so the reviewer
    sees the original pixels and the viewer draws the box server-side from the
    paired annotation (REQ-023). The ``.jpg`` and ``.txt`` share a stem and
    carry the originating camera key, so the pair is unambiguously associated
    (REQ-022). Returns the frame path on success, or None on failure (a failed
    capture must never break the detection loop).

    ``outcome`` (v0.3.0, REQ-022 additive reword): for a ``filtered`` capture,
    the confidence ladder's final decision -- ``"removed"`` (suppressed) or
    ``"kept"`` (KEPT via the inherited-confidence override) -- is appended to
    the shared stem (``<key>_<ts>_removed``), so a reviewer distinguishes the
    two outcomes from the filename alone without opening the annotation. The
    YOLO ``.txt`` label field stays the REAL detected class id regardless of the
    suffix (the outcome lives in the filename only). ``near_miss`` captures pass
    ``outcome=None`` (no suffix -- the streak has not reached the suppression
    threshold, so there is no outcome to record).
    """
    if img is None:
        return None
    try:
        out_dir = os.path.join(capture_dir, subdir)
        os.makedirs(out_dir, exist_ok=True)
        # microsecond + box-origin stem keeps concurrent per-camera saves
        # unique even within the same cycle.
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_key = str(key).replace(os.sep, "_").replace(" ", "_")
        stem = f"{safe_key}_{ts}"
        if outcome:
            # REQ-022 v0.3.0 reword: filename carries the confidence-ladder
            # outcome (removed / kept). Filename only -- never the label field.
            stem = f"{stem}_{outcome}"
        jpg_path = os.path.join(out_dir, f"{stem}.jpg")
        txt_path = os.path.join(out_dir, f"{stem}.txt")

        if not cv2.imwrite(jpg_path, img):
            logger.warning(
                "[{}] stationary-capture: cv2.imwrite failed for {}".format(
                    key, jpg_path
                )
            )
            return None
        h, w = img.shape[:2]
        write_stationary_capture_annotation(txt_path, [bb], [cl], w, h)
        logger.info(
            "[{}] stationary-capture ({}): saved pre-label {} + .txt".format(
                key, subdir, jpg_path
            )
        )
        return jpg_path
    except Exception as exc:  # never let a capture failure break detection
        logger.warning(
            "[{}] stationary-capture: save failed ({})".format(key, exc)
        )
        return None


def _sweep_capture_dir(capture_dir, retention_days, key):
    """Lazily delete captured .jpg/.txt pairs older than ``retention_days`` by
    file mtime, scanning both capture subdirectories (REQ-022).

    No background thread: this is called opportunistically from the capture
    path, rate-limited by the caller to at most once per bounded interval. Any
    error is swallowed so cleanup never breaks detection.
    """
    try:
        if retention_days is None or retention_days <= 0:
            return
        cutoff = datetime.datetime.now().timestamp() - (
            float(retention_days) * 86400.0
        )
        for subdir in _CAPTURE_SUBDIRS:
            d = os.path.join(capture_dir, subdir)
            if not os.path.isdir(d):
                continue
            for fname in os.listdir(d):
                if not (fname.endswith(".jpg") or fname.endswith(".txt")):
                    continue
                fpath = os.path.join(d, fname)
                try:
                    if os.path.getmtime(fpath) < cutoff:
                        os.remove(fpath)
                except OSError:
                    continue
    except Exception as exc:
        logger.warning(
            "[{}] stationary-capture sweep failed ({})".format(key, exc)
        )


# @MX:ANCHOR: [AUTO] _stationary_consult -- the geometric stationary-signal state machine (REQ-008..REQ-013), MERGED into check_bb_on_background()'s per-box loop (v0.3.0).
# @MX:REASON: fan_in >= 3 -- called from check_bb_on_background(), exercised by the AC-002..006/011..015 gate tests, and the sole per-cycle geometric-bookkeeping entry point (filter_stationary_objects() retired).
def _stationary_consult(boxes, clss, store, args, key, img=None, confs=None):
    """Per-cycle geometric stationary-signal consultation (SPEC-STATIONARY-GATE-001 v0.3.0).

    This is the geometric track bookkeeping formerly carried by the separate
    ``filter_stationary_objects()`` gate, now MERGED into
    ``check_bb_on_background()``'s per-box loop (REQ-005). It runs the greedy
    centroid/IoU match of current detections to existing tracks (REQ-008),
    streak bookkeeping (REQ-009..REQ-012), and track eviction at
    ``stationary_max_misses`` (REQ-013), using ONLY bbox geometry (centroid +
    size -- no pixel values, no fgmask, no background model; REQ-001).

    It returns ``(stationary_flags, matched_tracks)`` -- one entry per input
    box, index-aligned with ``boxes``:

    - ``stationary_flags[i]`` is True iff box ``i`` matched a track whose
      ``stationary_streak`` has reached ``stationary_streak_threshold`` this
      cycle (REQ-014). ``check_bb_on_background()`` OR's this flag into its
      background-candidate decision and routes the result through its EXISTING
      confidence ladder (REQ-025). This helper does NOT itself suppress or keep
      any box -- the confidence-ladder decision lives in the caller, so the
      geometry and the confidence-compensation stay cleanly separated.
    - ``matched_tracks[i]`` is the ``StationaryTrack`` box ``i`` matched (or
      None for a freshly-created track), for the caller's use if needed.

    When the gate enable flag is off OR no store is supplied, this is a pure
    no-op: it creates no tracks, touches no state, and returns "no box is
    stationary" for every box, so the caller's motioness/MOG2 path behaves
    byte-identically to the pre-SPEC code (REQ-006, AC-007/AC-008).

    ``img`` / ``confs`` (v0.2.0 + v0.3.0): when the capture layer is enabled
    (``stationary_capture_enable``) AND a frame is supplied, near-stationary
    (near-miss) and suppressed-threshold (filtered) detections are saved as YOLO
    pre-labels for human review (REQ-017..022). The filtered filename carries
    the confidence-ladder outcome suffix (removed / kept) derived from ``confs``
    and the EXISTING ``conf_thresh1_background`` threshold (REQ-022 v0.3.0
    reword). The capture layer is a pure observer: it never changes which boxes
    are stationary, and is fully inert when disabled or no frame is given
    (AC-018). The gate computes zero pixel values; the capture layer merely
    writes whole frames (image I/O, not a gating signal).
    """
    n = len(boxes)
    no_flags = [False] * n
    no_tracks = [None] * n

    if store is None or not getattr(args, "stationary_gate_enable", False):
        return no_flags, no_tracks

    pos_tol = float(args.stationary_pos_tol)
    size_tol = float(args.stationary_size_tol)
    streak_threshold = int(args.stationary_streak_threshold)
    max_misses = int(args.stationary_max_misses)

    # --- v0.2.0 capture layer config (independent of the gate enable flag) ---
    capture_enabled = bool(getattr(args, "stationary_capture_enable", False))
    capture_dir = None
    near_miss_streak = None
    retention_days = None
    conf_thresh1 = float(getattr(args, "conf_thresh1_background", 0.0))
    if capture_enabled and img is not None:
        near_miss_fraction = float(
            getattr(args, "stationary_capture_near_miss_fraction", 0.8)
        )
        # first streak at which a near-miss is captured; clamp to
        # [1, streak_threshold] so a near-miss can fire at least once and
        # never at or above the full suppression threshold itself.
        near_miss_streak = max(
            1, min(streak_threshold, ceil(near_miss_fraction * streak_threshold))
        )
        capture_dir = resolve_capture_dir(args)
        retention_days = getattr(args, "stationary_capture_retention_days", 30)
    else:
        capture_enabled = False  # normalize: no frame -> treat as disabled

    detections = []
    for i in range(n):
        bb = boxes[i]
        detections.append((i, bb, _centroid_of(bb), _size_of(bb)))

    existing = store.tracks()
    matched_track = {}          # det_index -> StationaryTrack
    used_tracks = set()         # id(track) of tracks already claimed this cycle

    # --- greedy match: centroid-distance primary, IoU tie-break (REQ-008) ---
    for det_i, bb, c_new, _s_new in detections:
        best = None
        best_dist = None
        best_iou = None
        for tr in existing:
            if id(tr) in used_tracks:
                continue
            if not _within_pos_tol(tr.centroid, c_new, pos_tol):
                continue
            dx = c_new[0] - tr.centroid[0]
            dy = c_new[1] - tr.centroid[1]
            dist = dx * dx + dy * dy
            iou = _iou(tr.bbox, bb)
            if best is None or dist < best_dist or (
                dist == best_dist and iou > best_iou
            ):
                best = tr
                best_dist = dist
                best_iou = iou
        if best is not None:
            matched_track[det_i] = best
            used_tracks.add(id(best))

    stationary_flags = [False] * n
    matched_out = [None] * n

    # --- per-detection state update + stationary-signal determination ---
    for det_i, bb, c_new, s_new in detections:
        tr = matched_track.get(det_i)
        if tr is None:
            # REQ-011: unmatched detection -> new track at streak 0
            store.add(StationaryTrack(bb, c_new, s_new))
            continue

        matched_out[det_i] = tr
        tr.miss_count = 0  # matched this cycle
        if _within_pos_tol(tr.centroid, c_new, pos_tol) and _within_size_tol(
            tr.size, s_new, size_tol
        ):
            tr.stationary_streak += 1          # REQ-009
        else:
            tr.stationary_streak = 0           # REQ-010 (matched but moved)
            # REQ-019: a streak reset makes the track capturable afresh after
            # it re-stabilises -- clear BOTH one-shot capture flags.
            tr.near_miss_saved = False
            tr.filtered_saved = False
        # refresh the track's geometry to the current observation
        tr.bbox = bb
        tr.centroid = c_new
        tr.size = s_new

        if tr.stationary_streak >= streak_threshold:
            # REQ-014: raise the geometric-stationary signal for this box. The
            # final suppress-vs-keep decision is the caller's -- it OR's this
            # flag into its background-candidate determination and routes it
            # through the EXISTING confidence ladder (REQ-025). This helper does
            # NOT drop the box; it only reports the signal.
            stationary_flags[det_i] = True

        # --- v0.2.0 capture triggers (REQ-018/REQ-019) ---
        # Two independent one-shot save triggers evaluated against the same
        # per-track streak. Near-miss precedes filtered chronologically; both
        # can fire across the track's lifetime, each at most once per streak
        # episode. Capture never affects the stationary signal above.
        if capture_enabled:
            if (
                tr.stationary_streak >= streak_threshold
                and not tr.filtered_saved
            ):
                # REQ-022 v0.3.0: record the confidence-ladder outcome in the
                # filtered filename. The outcome mirrors check_bb_on_background()'s
                # decision for a stationary box: KEPT ("kept") when its confidence
                # clears the EXISTING override threshold, else suppressed
                # ("removed"). The YOLO .txt label stays the real class id.
                cf = confs[det_i] if confs is not None else None
                if cf is None:
                    outcome = None
                elif float(cf) < conf_thresh1:
                    outcome = "removed"
                else:
                    outcome = "kept"
                _save_capture_prelabel(
                    capture_dir, _CAPTURE_FILTERED_SUBDIR,
                    key, img, bb, clss[det_i], outcome=outcome,
                )
                tr.filtered_saved = True
            elif (
                tr.stationary_streak >= near_miss_streak
                and not tr.near_miss_saved
            ):
                # near-miss: no outcome suffix -- the streak has not reached the
                # suppression threshold, so there is no outcome to record.
                _save_capture_prelabel(
                    capture_dir, _CAPTURE_NEAR_MISS_SUBDIR,
                    key, img, bb, clss[det_i],
                )
                tr.near_miss_saved = True

    # --- miss handling + eviction for tracks unmatched this cycle ---
    for tr in existing:
        if id(tr) in used_tracks:
            continue
        # REQ-012 / REQ-016: increment miss_count, do NOT reset streak on a
        # transient unmatched (flicker) cycle.
        tr.miss_count += 1
        if tr.miss_count >= max_misses:       # REQ-013
            store.remove(tr)

    # --- v0.2.0 lazy retention sweep (REQ-022) ---
    # Opportunistic, rate-limited cleanup -- no background thread. Runs at most
    # once per bounded interval per store, after the cycle's own saves.
    if capture_enabled:
        now_ts = datetime.datetime.now().timestamp()
        if (now_ts - store._last_sweep_ts) >= _CAPTURE_SWEEP_MIN_INTERVAL_SEC:
            store._last_sweep_ts = now_ts
            _sweep_capture_dir(capture_dir, retention_days, key)

    return stationary_flags, matched_out
