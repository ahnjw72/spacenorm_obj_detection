"""spacenorm_obj_detection.py

This script demonstrates how to do real-time object detection with
Ultralytics YOLOv11 model.

"""
import sys
import faulthandler
import signal

faulthandler.enable(file=sys.stderr)
faulthandler.register(signal.SIGUSR1, all_threads=True)
faulthandler.dump_traceback_later(300, repeat=True)

import os, subprocess, threading
import time
import random
from collections import deque
import datetime
import html
import logging
import logging.handlers as handlers
import copy
import csv
import cv2
import traceback
import json
import paho.mqtt.client as mqtt
from pathlib import Path
from types import SimpleNamespace

from flask import Flask, Response

from .utils.yolo_classes import get_cls_dict
from .utils.cctv_camera import RTSP_Camera
from .utils.visualization import BBoxVisualization
from .utils.kakao_messaging import refreshToken, kakaoMsgSend

from .utils.post_processing import remove_outside_ROI, select_car_related_results, filter_only_person, filter_small_objects, check_bb_on_background, draw_roi_overlay, StationaryTrackStore, resolve_capture_dir, _CAPTURE_SUBDIRS
from ultralytics.utils import SETTINGS
SETTINGS.update({'sync': False})

from .utils.yolo_inference import make_yolo_annotation_file, create_yolo_model, yolo_inference_image, record_detection_result
from .utils.config_loader import SpacenormConfigLoader
from .utils.dynamic_config import (
    fetch_dynamic_config, diff_configs, requires_thread_restart, save_and_upload_snapshot,
    get_last_raw_responses,
    STATUS_CONNECTED, STATUS_RTSP_UNREACHABLE,
)
from .utils.metrics import (
    start_metrics_server, detector_threads_active, detector_threads_expected,
    camera_last_frame_timestamp, occupancy_reported, mqtt_connected,
    detection_interval_seconds, detection_period_configured_seconds,
    set_camera_info, set_camera_status, remove_camera_metrics,
)
from .utils.remote_write import start_remote_write_sender, push_occupancy_live

import urllib.parse

METRICS_PORT = 9000
SNAPSHOT_PORT = 8081

cctv_ID = {}
RTSP_Camera_dict = {}

# dynamic-method only: keys from the most recent fetch_dynamic_config() call
# that failed validation and so never entered cctv_ID. Lets
# dynamic_config_refresh_loop() tell "still failing" (key reappears in the
# new fetch's failure set) apart from "sensor dropped out of the API
# response entirely" (key disappears from both cctv_ID and the failure set),
# so the latter's dashboard row can be cleared instead of left stale.
previous_failed_keys = set()

# dynamic-method only: key -> {'thread': Thread, 'stop_event': Event, 'cam': RTSP_Camera}
detector_registry = {}
registry_lock = threading.Lock()

# key -> (boxes, confs, clss, types, motionesses, timestamp), updated once per
# detector_per_cam() loop iteration. Backs the on-demand /snapshot/<camera>
# endpoint so it can draw the most recently computed detection boxes without
# re-running inference per HTTP request.
latest_detection_result = {}
latest_detection_result_lock = threading.Lock()

# Set once in detector_YOLO_multithreaded(); read by the /snapshot/<camera>
# route to draw bounding boxes the same way detector_per_cam() does.
vis_global = None

# Set once in detector_YOLO_multithreaded(); read ONLY by the read-only
# stationary-audit viewer routes (SPEC-STATIONARY-GATE-001 v0.2.0) to resolve
# the capture output directory via resolve_capture_dir(). The viewer never
# mutates it (REQ-024).
args_global = None

lock_kakao_code = threading.Lock()

SOURCE_CODE_URL = "https://github.com/ahnjw72/spacenorm_obj_detection"

# Minimal Flask app -- just the on-demand snapshot endpoint (§4 of
# docs/prometheus_grafana_monitoring_plan.md). No templating, no MJPEG
# streaming, no selected-camera state; replaces the old video-streaming UI
# that used to live on this same port.
app = Flask(__name__)
app.secret_key = 'abcde'

@app.after_request
def add_source_code_header(response):
    """AGPL-3.0 compliance: expose source code URL to all HTTP responses."""
    response.headers["X-Source-Code"] = SOURCE_CODE_URL
    return response


@app.route("/snapshot/<path:camera>")
def snapshot(camera):
    """On-demand snapshot: the frame the last detection cycle actually ran
    on, overlaid with its own bounding boxes + ROI, returned directly -- no
    disk write, no background writer thread. Capture only happens when this
    route is actually hit (Grafana dashboard load / manual refresh), never
    on a fixed interval. See docs/prometheus_grafana_monitoring_plan.md §4.

    Uses the frame cached alongside its detection result rather than a
    fresh cam.read() -- a fresh frame would show boxes computed on a
    different, earlier frame, since the live RTSP stream moves on while
    inference runs (confirmed live: boxes and image visibly desynced,
    worse under load or on fast-moving scenes). Tradeoff: the shown frame
    lags by about one detection cycle, same as the boxes already did --
    but image and boxes now always correspond to the same instant. Falls
    back to a fresh cam.read() with no boxes only before the first
    detection cycle completes for this camera.
    """
    cam = RTSP_Camera_dict.get(camera)
    if cam is None:
        return Response(f"unknown camera: {camera}", status=404)

    with latest_detection_result_lock:
        cached = latest_detection_result.get(camera)

    if cached is not None:
        boxes, confs, clss, types, motionesses, _ts, img = cached
        if vis_global is not None:
            img = vis_global.draw_bboxes(img.copy(), boxes, confs, clss, types, motionesses)
    else:
        img = cam.read()
        if img is None:
            return Response(f"no frame currently available for: {camera}", status=503)

    roi = cctv_ID.get(camera, {}).get('ROI')
    if roi:
        img = draw_roi_overlay(img, roi)

    ok, encoded = cv2.imencode('.jpg', img)
    if not ok:
        return Response("failed to encode snapshot", status=500)

    return Response(encoded.tobytes(), mimetype='image/jpeg')


@app.route("/config/<path:camera>")
def camera_config(camera):
    """On-demand configuration info for one camera: RTSP URI (with its
    embedded credentials), ROI vertices, and min_obj_size_ratio. Backs the
    'Per-Camera' dashboard's "Show configuration" button.

    Deliberately NOT a Prometheus metric: spacenorm_camera_info excludes
    credentials and the raw URI because a Prometheus label is scraped on a
    fixed interval and stored indefinitely in the TSDB, visible to every
    consumer of :9000/metrics forever (see
    docs/prometheus_grafana_monitoring_plan.md §2). This route returns the
    info only when requested and persists nothing -- a narrower exposure,
    but still no authentication beyond the monitoring gateway's camera-name
    allowlist (the same trust posture /snapshot/<camera> above already
    has). Reachable only through whatever network boundary gates the
    monitoring gateway itself.
    """
    entry = cctv_ID.get(camera)
    if entry is None:
        return Response(f"unknown camera: {camera}", status=404)

    roi = entry.get('ROI')
    roi_vertices = roi.get('vertices') if roi else None
    min_obj_size_ratio = entry.get('min_obj_size_ratio')

    lines = [
        f"camera: {camera}",
        f"RTSP URI: {entry.get('uri', '(not set)')}",
        f"ROI vertices: {roi_vertices if roi_vertices is not None else '(none)'}",
    ]
    if min_obj_size_ratio is not None:
        lines.append(f"min_obj_size_ratio: {min_obj_size_ratio}")

    body = "\n".join(html.escape(line) for line in lines)
    return Response(f"<pre>{body}</pre>", mimetype='text/html')


@app.route("/dynamic_config")
def dynamic_config_raw():
    """Pretty-printed, unmodified JSON of this site's most recent vision_nodes
    API response(s) -- the "dynamic" CCTV configuration method's raw data,
    one entry per cfg.user_groups entry, exactly as fetch_dynamic_config()
    last received it (not the derived cctv_ID entries /config above shows).
    Backs the Fleet Overview dashboard's "Show CCTV config" button.

    Static-method sites, or a dynamic-method site before its first
    successful fetch, have nothing to show here.
    """
    raw_responses = get_last_raw_responses()
    if not raw_responses:
        return Response(
            "no dynamic-config data available yet (static method, or no successful vision_nodes fetch so far)",
            status=404,
        )

    body = json.dumps(raw_responses, indent=2, ensure_ascii=False, default=str)
    return Response(f"<pre>{html.escape(body)}</pre>", mimetype='text/html')


# ---------------------------------------------------------------------------
# SPEC-STATIONARY-GATE-001 v0.2.0 — read-only stationary-audit web viewer.
#
# Two routes on this SAME Flask app (no second server/process):
#   /stationary_audit                       -- listing of captured pre-labels
#   /stationary_audit/view/<kind>/<name>    -- server-side annotated render
#
# The viewer is read-only with respect to the detection runtime, the track
# stores, and the config (REQ-024 / AC-026): it only READS captured pre-label
# frames + their paired YOLO .txt from the resolved capture directory and
# draws the box server-side with the EXISTING BBoxVisualization.draw_bboxes().
# No client-side JavaScript, no label editing, no write to anything. Matches
# the existing /snapshot and /config routes' unauthenticated local trust
# posture.
# ---------------------------------------------------------------------------

def _resolve_audit_dir():
    """Resolve the capture output directory for the viewer (read-only).

    Delegates to the same resolve_capture_dir() the capture layer uses
    (env var SPACENORM_STATIONARY_GATE_AUDIT_DIR first, else the
    stationary_gate_audit_dir config key), so the viewer and the writer agree
    on the directory. Falls back to the env var / default when the flattened
    args are not yet available (viewer hit before detection started).
    """
    if args_global is not None:
        return resolve_capture_dir(args_global)
    env_dir = os.environ.get("SPACENORM_STATIONARY_GATE_AUDIT_DIR", "")
    return env_dir or "./logs/stationary_audit"


@app.route("/stationary_audit")
def stationary_audit_list():
    """List captured near-miss / filtered pre-labels for human review (REQ-023).

    Minimal HTML (no client-side JS), matching the /dynamic_config <pre> style.
    Filtered and near-miss captures are listed under separate headings so a
    reviewer can tell them apart, each linking to the server-side render route.
    """
    audit_dir = _resolve_audit_dir()
    sections = []
    total = 0
    for kind in _CAPTURE_SUBDIRS:
        sub = os.path.join(audit_dir, kind)
        rows = []
        if os.path.isdir(sub):
            # pair by stem: list a row per .jpg that has a matching .txt
            names = sorted(
                f for f in os.listdir(sub) if f.endswith(".jpg")
            )
            for jpg in names:
                stem = jpg[:-4]
                has_txt = os.path.isfile(os.path.join(sub, f"{stem}.txt"))
                safe = html.escape(jpg)
                link = f"/stationary_audit/view/{html.escape(kind)}/{safe}"
                raw_link = f"/stationary_audit/raw/{html.escape(kind)}/{safe}"
                flag = "" if has_txt else "  (no annotation .txt)"
                rows.append(
                    f'  <a href="{link}">{safe}</a>'
                    f'  [<a href="{raw_link}">raw</a>]{flag}'
                )
                total += 1
        heading = f"[{kind}] ({len(rows)} pre-labels)"
        body = "\n".join(rows) if rows else "  (none)"
        sections.append(f"{heading}\n{body}")

    header = (
        f"stationary-audit pre-labels (read-only review) -- dir: "
        f"{html.escape(audit_dir)}\n"
        f"total: {total}\n"
    )
    pre_body = header + "\n" + "\n\n".join(sections)
    return Response(f"<pre>{pre_body}</pre>", mimetype='text/html')


@app.route("/stationary_audit/view/<kind>/<path:name>")
def stationary_audit_view(kind, name):
    """Render a captured pre-label frame with its YOLO box drawn server-side
    (REQ-023), returned as image/jpeg exactly like /snapshot.

    Reads the raw .jpg + paired .txt, converts the YOLO-normalized boxes back
    to pixel xyxy, and draws them with the EXISTING BBoxVisualization using the
    REAL class labels from the annotation. Read-only: no write, no runtime or
    config mutation (REQ-024 / AC-026).
    """
    if kind not in _CAPTURE_SUBDIRS:
        return Response(f"unknown capture kind: {kind}", status=404)
    # basename-only guard against path traversal (read-only route, but keep the
    # file access confined to the capture subdirectory).
    base = os.path.basename(name)
    if not base.endswith(".jpg"):
        return Response("not a pre-label frame", status=404)

    audit_dir = _resolve_audit_dir()
    sub = os.path.join(audit_dir, kind)
    jpg_path = os.path.join(sub, base)
    if not os.path.isfile(jpg_path):
        return Response(f"pre-label not found: {kind}/{base}", status=404)

    img = cv2.imread(jpg_path)
    if img is None:
        return Response("failed to read pre-label frame", status=500)

    h, w = img.shape[:2]
    txt_path = os.path.join(sub, f"{base[:-4]}.txt")
    boxes, confs, clss, types, motionesses = [], [], [], [], []
    if os.path.isfile(txt_path):
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    cl = int(float(parts[0]))
                    cx, cy, bw, bh = (float(p) for p in parts[1:])
                except ValueError:
                    continue
                x1 = int((cx - bw / 2.0) * w)
                y1 = int((cy - bh / 2.0) * h)
                x2 = int((cx + bw / 2.0) * w)
                y2 = int((cy + bh / 2.0) * h)
                boxes.append([x1, y1, x2, y2])
                confs.append(1.0)          # pre-label: no stored score
                clss.append(cl)            # REAL detected class id
                types.append(0)            # normal-object color in draw_bboxes
                motionesses.append(-1)

    if boxes and vis_global is not None:
        img = vis_global.draw_bboxes(img, boxes, confs, clss, types, motionesses)

    ok, encoded = cv2.imencode('.jpg', img)
    if not ok:
        return Response("failed to encode pre-label render", status=500)
    return Response(encoded.tobytes(), mimetype='image/jpeg')


@app.route("/stationary_audit/raw/<kind>/<path:name>")
def stationary_audit_raw(kind, name):
    """Serve a captured pre-label frame UNMODIFIED (no boxes drawn).

    Unlike /stationary_audit/view/... which decodes the frame and draws the
    YOLO boxes server-side, this route returns the raw .jpg bytes exactly as
    they were saved to the capture directory -- byte-for-byte fidelity to the
    file on disk, with no cv2 decode/re-encode round-trip. Lets a reviewer
    download the original capture without any annotation overlay.

    Same kind validation, basename path-traversal guard, and existence check
    as the /view route. Read-only (REQ-024 / AC-026): no write, no runtime or
    config mutation.
    """
    if kind not in _CAPTURE_SUBDIRS:
        return Response(f"unknown capture kind: {kind}", status=404)
    # basename-only guard against path traversal (read-only route, but keep the
    # file access confined to the capture subdirectory).
    base = os.path.basename(name)
    if not base.endswith(".jpg"):
        return Response("not a pre-label frame", status=404)

    audit_dir = _resolve_audit_dir()
    sub = os.path.join(audit_dir, kind)
    jpg_path = os.path.join(sub, base)
    if not os.path.isfile(jpg_path):
        return Response(f"pre-label not found: {kind}/{base}", status=404)

    with open(jpg_path, "rb") as f:
        raw_bytes = f.read()
    return Response(raw_bytes, mimetype='image/jpeg')


PKG_NAME = Path(__file__).parent.name

WINDOW_NAME = 'TrtYOLODemo' 
 
CONF_THRESH = 0.0
CONF_THRESH1_BACKGROUND = 0.0
CONF_THRESH2_BACKGROUND = 0.0

BACKGROUND_THRESH1 = 0.0 # if the normalized(by the size of bb) sum of foreground pixel values in a bounding box is greater than this threshold, the bb is assumed to be foreground object.
BACKGROUND_THRESH2 = 0.0
BACKGROUND_THRESH3 = 0.0 # smaller than this value means the bb is surely background.

"""
   'motioness' (refer to check_bb_on_background())
    ^
    |                              |
    |              P(type 0)       |
 m1 |-------------------------------
    |                  |           |
    |                  |           |
    |       B(type 1)  |P(type -1) |   
    |                  |           |
    |                  |           |
 m2 |-------------------------------
    |         B(type 2)   |P(type -2)   
    |                     |        |
 m3 |-------------------------------
    |              B(type 3)       |   
    |                              |
    |---------------------------------> threshold
    ^                  ^  ^       1.0
    |                  |  |   
    |                  |  |  
 conf_thresh           t1 t2

 where,
    m1: BACKGROUND_THRESH1 (1.0 --> 5.0(2023.06.20))
    m2: BACKGROUND_THRESH2 (0.2 --> 2.0(2023.06.20))
    m3: BACKGROUND_THRESH3 (0.11 --> 1.0(2023.06.20)) (<-- when motioness is below this value, detected obj is always reported as background to reduce false positive)
    t1: CONF_THRESH1_BACKGROUND (0.7)
    t2: CONF_THRESH2_BACKGROUND (0.95)

 BB colors in nvr_file_detection
    Person(type  0): RED
    Person(type -1): GREEN
    Person(type -2): GREEN
    Background(type 1): BLUE
    Background(type 2): BLUE
    Background(type 3): BLACK

"""
 
SPACENORM_DETECTION_PERIOD_SEC = 3.0 # default target interval between detection checks; overridden from cfg.detection_period in main() before any thread starts, and never mutated afterwards

SPACENORM_HEARTBEAT_PERIOD_SEC = 300 # every 5 minutes

KAKAO_CODE_JSON_FILE = f"./{PKG_NAME}/utils/kakao_code.json"

spacenorm_key_list = []

# initialize logging system -- ahnjw,2020.12.03
MAX_LOG_BYTES = 500*1024*1024

# logger = logging.getLogger('spacenorm_person_detect')

# 참고 : https://chatgpt.com/share/6963203e-8938-8009-8444-b44a55c38ac7
APP_LOGGER_NAME = __package__ or __name__.split(".", 1)[0]
logger = logging.getLogger(APP_LOGGER_NAME)

logger.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(message)s') 



def process_spacenorm_devicekey_file(args):
    args_dict = {}
    with open(args.spacenorm_devicekey_file, 'r') as f:
        lines = f.read().splitlines()
        for line in lines:
            if line[0] == '#':
                continue
            new_args = copy.copy(args)
            new_args.spacenorm_device_key = line
            args_dict[line] = new_args

    return args_dict
 
       
def report_via_mqtt(num_detected_boxes, mqtt_client, mqtt_topic, key):
    mqtt_msg = f"{{\"v\":{num_detected_boxes}}}"
    result_mqtt = mqtt_client.publish(mqtt_topic, mqtt_msg)
    if result_mqtt.rc == mqtt.MQTT_ERR_SUCCESS:
        logger.debug(f"[{key}] Publish succeeded : {mqtt_msg}")
    else:
        logger.error(f"[{key}] Publish failed with error code: {result_mqtt.rc}")

def detector_per_cam(cam, key, model, imgsz, args, vis, yolo_lock, detect_csv_writer, detect_csv_writer_lock, stop_event=None):
    """
    Thread function for each cam (ex. of key: 'B1F_Food')

    stop_event: when provided (dynamic config method), the loop exits once
    it is set, so the thread can be stopped when its sensor is removed from
    the dynamic configuration. None (static method) means run forever, as before.
    """
    assert(key == args.spacenorm_device_key)
    assert(vis)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    fgbg = cv2.createBackgroundSubtractorMOG2()

    # SPEC-STATIONARY-GATE-001: one per-camera geometric track store, created
    # once here (same lifecycle as kernel/fgbg above) and reused every cycle --
    # never recreated per cycle (REQ-003).
    stationary_track_store = StationaryTrackStore()

    # FIXME: (2025.11.17) 아래의 값은 조명 변화에 의한 오인식을 완화하기 위한 테스트 값임.
    fgbg.setVarThreshold(50)
    fgbg.setDetectShadows(False)
    
    logger.info(f"[{key}] MOG2 : varThreshold = {fgbg.getVarThreshold()}")
    logger.info(f"[{key}] MOG2 : detectShadows = {fgbg.getDetectShadows()}")

    # logger.info(f"[{key}] Creat an RTSP_Camera..")
    # cam = RTSP_Camera(args, cctv_ID)
    
    # logger.info(f"[{key}] Camera is successfully opened")
    
    fps = 0.0
    temp_cnt = 0
    KAKAO_MSG_SEND_THRESHOLD = 200 # send kakao msg for every this number of 'read None's.
    prev_reported_boxes = -1
    consecutive_read_none = 0
    accumulated_time = 0.0    
    tic_toc = 0
    frame_idx = 0

    prevent_report = args.prevent_report
    
    consecutive_frame_with_persons = 0

    mqtt_broker_addr = None
    mqtt_broker_port = None
    mqtt_client = None
    mqtt_connected.labels(camera=key).set(0)
    if 'mqtt_broker_addr' in cctv_ID[key] and 'mqtt_broker_port' in cctv_ID[key]:
        # Initialize mqtt client
        mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1)
        # print(f"{cctv_ID[key]['mqtt_broker_addr']}, {cctv_ID[key]['mqtt_broker_port']}")
        mqtt_broker_addr = cctv_ID[key]['mqtt_broker_addr']
        if mqtt_broker_addr:
            if mqtt_broker_addr == 'localhost':
                mqtt_broker_addr = '172.17.0.1' # FIXME: should be made more general
            mqtt_broker_port = cctv_ID[key]['mqtt_broker_port']
            mqtt_topic = f"spacenorm/{cctv_ID[key]['device_id']}/PS" # spacenorm/<디바이스ID>/PS
            mqtt_client.connect(mqtt_broker_addr, int(mqtt_broker_port))
            mqtt_client.subscribe(mqtt_topic)
            mqtt_client.loop_start()
            mqtt_connected.labels(camera=key).set(1)
            logger.info(f"[{key}] MQTT client connected to {mqtt_broker_addr}:{mqtt_broker_port} and subscribed to {mqtt_topic}")

    while not cam.isOpened(): # When the RTSP is not opened yet, we try to open here before entering the main detection loop below.
        logger.info(f"[{key}] cam.isOpened() = {cam.isOpened()} --> try to open RTSP")
        cam._open()
        time.sleep(2.0)

    # Upload the due snapshot (if any) as soon as this camera is ready, instead
    # of waiting for the next periodic dynamic-config-refresh cycle -- covers
    # service startup, a newly-added camera, and a thread restart alike. A
    # no-op for the static config method (its cctv_ID entries carry no
    # snapshot_update_required field).
    save_and_upload_snapshot(key, cam, cctv_ID.get(key, {}))

    # SPACENORM_DETECTION_PERIOD_SEC is fixed for the process lifetime (set
    # once in main(), before any detector thread starts -- see its module-level
    # comment), so this is a one-time gauge set, not something that needs
    # refreshing inside the loop below.
    detection_period_configured_seconds.labels(camera=key).set(SPACENORM_DETECTION_PERIOD_SEC)

    prev_tic = time.time()
    detection_interval_window = deque(maxlen=5)
    while stop_event is None or not stop_event.is_set():
        tic = time.time()

        duration_betn_read_calls = tic - prev_tic
        logger.debug(f"[{key}] duration bet'n cam.read() calls: {duration_betn_read_calls:.2f}s (detection_period = {SPACENORM_DETECTION_PERIOD_SEC}s)")
        prev_tic = tic

        detection_interval_window.append(duration_betn_read_calls)
        detection_interval_seconds.labels(camera=key).set(
            sum(detection_interval_window) / len(detection_interval_window))

        img = cam.read()

        # cam.read() returns the last successfully grabbed frame forever
        # once one exists -- it never goes back to None on a dead
        # connection (see RTSP_Camera.is_stale()'s docstring). So "img is
        # None" alone can't detect a camera that's actually unreachable;
        # is_stale() is what catches that case.
        if img is None or cam.is_stale():
            set_camera_status(key, STATUS_RTSP_UNREACHABLE)
            logger.error(f"[{key}] no live frame available (cam.read() returned None or is_stale()) --> retry to read() after short sleep")
            time.sleep(1.0)  # Short sleep before retrying
            continue

        set_camera_status(key, STATUS_CONNECTED)
        camera_last_frame_timestamp.labels(camera=key).set(cam.last_frame_ts)

        (H, W) = img.shape[:2]

        toc4 = time.time()
        with yolo_lock:
            tic_yolo = time.time()
            
            boxes, confs, clss = yolo_inference_image(img, model, imgsz, args.conf_thresh)
            # format of boxes (list of xyxy):  [[566, 37, 600, 62], [710, 48, 787, 155]]

            toc_yolo = time.time()
            tic_toc_yolo = toc_yolo - tic_yolo
            logger.debug(f"[{key}] time taken in waiting for yolo_lock: {(tic_yolo-toc4)*1000:.2f}ms")
            logger.debug(f"[{key}] time taken by yolo_inference_image( ): {tic_toc_yolo*1000:.2f}ms ({1/tic_toc_yolo:.1f}fps)")

        toc2 = time.time()
        
        if args.detect_car_kumho:
            logger.debug(f"[{key}] before select_car_related_results() : boxes = {boxes}, confs = {confs}, clss = {clss}")
            boxes, confs, clss = select_car_related_results(boxes, confs, clss)
            logger.debug(f"[{key}] after  select_car_related_results() : boxes = {boxes}, confs = {confs}, clss = {clss}")
        else:
            boxes, confs, clss = filter_only_person(vis, boxes, confs, clss, img, key, False)

        if (len(boxes)>0) and ('min_obj_size_ratio' in cctv_ID[key]): # if there is min_obj_size_ratio, we remove boxes whose area is smaller than the ratio
            min_obj_size_ratio = cctv_ID[key]['min_obj_size_ratio'] # unit is %
            assert(min_obj_size_ratio > 0.0)
            logger.debug(f"[{key}] Before filter_small_objects(): num boxes = {len(boxes)}, boxes = {boxes}, min_obj_size_ratio = {min_obj_size_ratio}")
            boxes, confs, clss = filter_small_objects(key, boxes, confs, clss, min_obj_size_ratio, (H,W))

        if (len(boxes)>0) and ('ROI' in cctv_ID[key]): # if there is ROI information, we remove boxes outside the ROIs (polygons)
            logger.debug(f"[{key}] Before remove_outside_ROI(): num boxes = {len(boxes)}, boxes = {boxes}, ROI = {cctv_ID[key]['ROI']}")
            
            new_boxes, new_confs, new_clss = remove_outside_ROI(boxes, confs, clss, imgsz, cctv_ID[key]['ROI'], img, key, True) # cctv_ID[key]['ROI'] : {'img_w': 1920, 'img_h': 1080, 'vertices': [[[38, 528], [391, 491], [159, 1062], [521, 1041]]]}
            
            assert(len(new_boxes) == len(new_confs))
            assert(len(new_boxes) == len(new_clss))

            if (len(new_boxes) != len(boxes)):
                assert(len(new_boxes) < len(boxes))

                logger.debug(f"[{key}] After remove_outside_ROI(): num boxes = {len(new_boxes)}, boxes = {new_boxes}")

            boxes = new_boxes
            confs = new_confs
            clss = new_clss

        if args.background:
            if args.remove_background_bb:
                remove_member = True
            else:
                remove_member = False
            # remove or mark all bb's type in types list that is on the (assumed) background - ahnjw
            #
            # SPEC-STATIONARY-GATE-001 v0.3.0: the geometric stationary-object
            # suppression is now MERGED INTO check_bb_on_background()'s per-box
            # loop (REQ-005) -- the per-camera track store is passed in so the
            # function consults it inline and OR's the geometric-stationary
            # signal into its background-candidate decision before routing
            # through its EXISTING confidence ladder (REQ-025). The formerly
            # separate filter_stationary_objects() post-return call is RETIRED.
            # The enable-flag guard (REQ-005/006) and the capture layer live
            # INSIDE check_bb_on_background(); all five parallel lists stay
            # index-aligned (AC-015).
            tic_check_bb = time.time()
            boxes, confs, clss, types, motionesses = check_bb_on_background(
                img, boxes, confs, clss, remove_member, args, kernel, fgbg,
                store=stationary_track_store)
            toc_check_bb = time.time()
            tic_toc_check_bb = toc_check_bb - tic_check_bb
        else:
            types = [0]*len(boxes) # when we do not check background bb - ahnjw,2020.11.22
            motionesses = [0.0]*len(boxes) # keep the 5-list contract aligned

        assert(cam.spacenorm_api) # following code is only valid when spacenorm_api is not None

        toc3 = time.time()

        num_detected_boxes = len(boxes)
        if temp_cnt < 5: # do not report for the first five frames for background bb detection
            temp_cnt += 1
            logger.info(f"[{key}] skip initial {temp_cnt}-th frame")
            continue

        elif num_detected_boxes != prev_reported_boxes:
        # We only report num_detected_boxes when it is different from prev_reported_boxes.
        # (2023.06.22) But, when num_detected_boxes != 0, we skip this frame if there are fewer consecutively 
        # reported frames with person(s) than args.hysteresis since it is highly probable that this frame's
        # detected person is false positive. (removing 'detection flicker')

            if (num_detected_boxes != 0) and (consecutive_frame_with_persons < int(args.hysteresis)):
                logger.debug(f"[{key}] {num_detected_boxes} objetect detected, but do not report {consecutive_frame_with_persons}-th frame due to hysteresis ({args.hysteresis})")
                consecutive_frame_with_persons += 1
                continue

            if num_detected_boxes == 0:
                consecutive_frame_with_persons = 0

            if not prevent_report:

                occupancy_reported.labels(camera=key).set(num_detected_boxes)
                push_occupancy_live(key, num_detected_boxes)

                # If MQTT is enabled, publish the number of detected boxes to the MQTT broker
                if mqtt_broker_addr: # if MQTT is enabled
                    report_via_mqtt(num_detected_boxes, mqtt_client, mqtt_topic, key)
                
                r = cam.spacenorm_api.report('PS', cctv_ID[cam.spacenorm_device_key]['device_id'], num_detected_boxes, key)                
                logger.info("[{}] report # {}".format(key, num_detected_boxes))

                try: # to deal with the case that 'camera_snapshots'/'camera_snapshot_originals' fields are missing in r.json()['result'][0]
                    data = r.json()
                    result0 = data['result'][0]

                    if args.detect_car_kumho:
                        msg = f"{num_detected_boxes} car(s) detected. detected_at: {tic}"
                    else:
                        msg = f"{num_detected_boxes} person(s) detected. detected_at: {tic}"

                    # key can contain '/' (e.g. "... S/G Robot #2"), which splits
                    # the f-string below into a path with a nonexistent
                    # subdirectory -- cv2.imwrite() then fails silently (no
                    # exception, just no file written) and the open() a few
                    # lines down throws FileNotFoundError, silently dropping the
                    # snapshot despite the report having already succeeded.
                    safe_key = key.replace('/', '_')

                    def _upload_snapshot(field, image_tag, img_to_write):
                        # 'camera_snapshots'/'camera_snapshot_originals' is a list because
                        # Gateway::report() can in principle send multiple 'vs' items in one
                        # call, each getting its own presigned_url/action_request_id. Today
                        # report() always sends a single 'vs' item, so the list always has
                        # exactly one entry; we only have one image (img_to_write) to upload
                        # per field, so if the server ever returns more than one entry here,
                        # only the first is processed and the rest are dropped with a warning
                        # rather than silently guessed at.
                        entries = result0.get(field) or []
                        if not entries:
                            return
                        if len(entries) > 1:
                            logger.warning(
                                f"[{key}] {field} has {len(entries)} entries but only a single "
                                f"{image_tag} image is available -- uploading to the first entry "
                                f"only, ignoring the rest")
                        image_filename = f'./{PKG_NAME}/AR_images/{image_tag}_{safe_key}_{tic}.jpg'
                        cv2.imwrite(image_filename, img_to_write)
                        logger.info(f"[{key}] --> AR comment with {image_tag} image: {image_filename}")

                        entry = entries[0]
                        # To deal with Korean charaters in image_filename: (ref: https://chat.openai.com/share/6bb6b9c4-163e-40ca-a7a6-549a37ae5e63)
                        with open(image_filename, 'rb') as f:
                            cam.spacenorm_api.AR_comment_with_files(
                                entry['presigned_url'], entry['public_url'],
                                entry['action_request_id'], entry.get('action_request_comment_id'),
                                f, urllib.parse.quote(image_filename), msg, key)
                        os.remove(image_filename)
                        logger.debug(f"[{key}] --> Removed {image_filename}")

                    # logger.info(f"[{key}] Try to add AR comment with files")

                    # img.copy(): draw_bboxes() mutates its input in place, and img
                    # is now cached for the /snapshot endpoint (see latest_detection_result
                    # below) -- drawing directly on img here would leak these boxes into
                    # the cached frame, double-drawing them when the endpoint overlays
                    # its own boxes on top.
                    img_for_AR = vis.draw_bboxes(img.copy(), boxes, confs, clss, types, motionesses)

                    _upload_snapshot('camera_snapshots', 'boxed', img_for_AR)
                    _upload_snapshot('camera_snapshot_originals', 'org', img)

                except Exception as e:
                    logger.error(f"[{key}] Bypassing exception in snapshot upload")
                    logger.error(f"[{key}] Exception type: {type(e).__name__}")
                    logger.error(f"[{key}] Exception value: {str(e)}")

                # # If MQTT is enabled, publish the number of detected boxes to the MQTT broker
                # if mqtt_broker_addr: # if MQTT is enabled
                #     report_via_mqtt(num_detected_boxes, mqtt_client, mqtt_topic, key)

            else:
                logger.info("[{}] detected # {}".format(key, num_detected_boxes))
                logger.info(f"[{key}] But reporting is prevented for testing ...")

            prev_reported_boxes = num_detected_boxes

        else:
            logger.info("[{}] same as before # {} -> do not report..".format(key, num_detected_boxes))

        # Record detection result for further investigation ------------------------------------
        if (num_detected_boxes > 0) and args.record_detection_result:

            with detect_csv_writer_lock:
                # img.copy(): record_detection_result() draws boxes on its img
                # argument in place, and img is cached below for the /snapshot
                # endpoint -- passing the shared reference here would leak these
                # boxes into the cached frame, double-drawing them later.
                record_detection_result(key, boxes, confs, clss, types, motionesses, detect_csv_writer, img.copy(), vis, args, frame_idx)

            frame_idx = (frame_idx + 1) % args.max_images_in_output
        # --------------------------------------------------------------------------------------

        # Cache the latest computed detection result TOGETHER WITH the exact
        # frame it was computed on, so the on-demand /snapshot/<camera>
        # endpoint (§4) draws boxes on the frame they actually match,
        # without re-running inference. A fresh cam.read() at request time
        # would show boxes computed on a different, earlier frame -- the
        # live RTSP stream moves on while inference runs, so "freshest
        # frame + latest boxes" drifts out of sync (confirmed live).
        with latest_detection_result_lock:
            latest_detection_result[key] = (boxes, confs, clss, types, motionesses, tic, img)

        toc = time.time()
        tic_toc = toc-tic

        if (tic_toc < 0):
            logger.warning(f"[{key}] Error!! tic = {tic}, toc = {toc} --> tic_toc = toc-tic = {tic_toc}")
            assert(tic_toc > 0)
            
        curr_fps = 1.0 / tic_toc 
        # calculate an exponentially decaying average of fps number
        fps = curr_fps if fps == 0.0 else (fps*0.95 + curr_fps*0.05)

        # tic : cam.read() 직전
        # toc2 : yolo_inference_image() 직후
        # toc3 : postprocessing 직후
        # toc : report 및 AR comment 전송 직후
        time_for_inference = toc2 - tic
        time_for_postprocessing = toc3 - toc2
        time_for_report = toc - toc3

        logger.debug(f"[{key}] Total duration   : {tic_toc*1000:.2f}ms")
        logger.debug(f"[{key}]   inference({time_for_inference*1000:.2f}ms) + postprocessing({time_for_postprocessing*1000:.2f}ms) + report({time_for_report*1000:.2f}ms)")
        logger.info(f"[{key}] Total frame rate : {fps:.2f} fps\n")
        
        remaining_time = SPACENORM_DETECTION_PERIOD_SEC - tic_toc
        if remaining_time > 0:
            time.sleep(remaining_time)
        else:
            logger.warning("[{}] iteration took {:.2f}s, exceeding SPACENORM_DETECTION_PERIOD_SEC (= {}s) -- proceeding without extra sleep".format(key, tic_toc, SPACENORM_DETECTION_PERIOD_SEC))

        accumulated_time += time.time() - tic

        if (accumulated_time > SPACENORM_HEARTBEAT_PERIOD_SEC):
            logger.info(f"[{key}] Sending heartbeat..")
            cam.spacenorm_api.heartbeat([cctv_ID[key]['device_id']], key)

            # if do_not_report: # force reporting even in case of "do not report"
            #     if prev_reported_boxes >= 0: # to screen the case of just re-opened CCTV without any detection
            #         cam.spacenorm_api.report('PS', cctv_ID[key][0], prev_reported_boxes)
            if not prevent_report:
                if prev_reported_boxes >= 0: # to screen the case of just re-opened CCTV without any detection
                    cam.spacenorm_api.report('PS', cctv_ID[key]['device_id'], prev_reported_boxes, key)

                    # If MQTT is enabled, publish the number of detected boxes to the MQTT broker
                    if mqtt_broker_addr: # if MQTT is enabled
                        report_via_mqtt(prev_reported_boxes, mqtt_client, mqtt_topic, key)
            
            accumulated_time = 0            

# ------------------------- end of detector_per_cam() ---------------------------------------

def rtsp_read_watchdog(cameras, hang_sec=20):
    while True:
        now = time.time()
        logger.debug(f"(now = {now}) rtsp_read_watchdog is checking cam.read() status... ")
        for key in cameras:
            cam = cameras[key]
            hung_for = None
            with cam.read_lock:
                if cam.read_in_progress and (cam.last_read_enter_ts > cam.last_read_return_ts):
                    candidate_hung_for = now - cam.last_read_enter_ts
                    if candidate_hung_for >= hang_sec and not cam.read_hang_reported:
                        cam.read_hang_reported = True
                        hung_for = candidate_hung_for
                else:
                    cam.read_hang_reported = False
            if hung_for is not None:
                # Dump every thread's stack outside the lock, once per hang episode
                # (gated by read_hang_reported above) -- pinpoints exactly where the
                # stuck cap.read() (and everything else) is sitting, instead of
                # waiting for the next unconditional 300s faulthandler heartbeat.
                logger.warning(f"[{key}] cap.read() hung for {hung_for:.1f}s -- dumping all-thread stacks for diagnosis")
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        time.sleep(2)

def _publish_camera_info(key, entry, config_method):
    """Update the spacenorm_camera_info metric for one cctv_ID entry.

    Shared by init_cctv_data() (static), the initial dynamic-mode fetch in
    detector_YOLO_multithreaded(), and dynamic_config_refresh_loop()'s
    added/changed handling, so both config methods populate the same metric
    with no special-casing.
    """
    set_camera_info(
        camera=key,
        device_id=entry.get('device_id'),
        company_name=entry.get('company_name', ''),
        config_method=config_method,
        monitor_id=entry.get('monitor_id', ''),
        mqtt_broker_addr=entry.get('mqtt_broker_addr', ''),
        mqtt_broker_port=entry.get('mqtt_broker_port', ''),
        min_obj_size_ratio=entry.get('min_obj_size_ratio', ''),
        has_roi='ROI' in entry,
        user_group_index=entry.get('user_group_index'),
        vision_node_id=entry.get('vision_node_id'),
    )


def _publish_failed_statuses(failed_statuses, config_method):
    """Publish spacenorm_camera_info + spacenorm_camera_status for every
    sensor fetch_dynamic_config() could not turn into a runnable cctv_ID
    entry this cycle, so the CCTV configuration dashboard shows every
    sensor the VisionNode API maps to this deployment -- not just the ones
    currently running -- with a cause for each one that isn't.

    `_publish_camera_info` reads an entry via .get(..., default) for every
    optional field, so the info_fields dict built by
    dynamic_config._status_info_fields() (a strict subset of a real
    cctv_ID entry's keys) is accepted unchanged.
    """
    for key, (status, info_fields) in failed_statuses.items():
        _publish_camera_info(key, info_fields, config_method)
        set_camera_status(key, status)


def _build_per_key_args(args, key):
    """Return a per-key copy of `args` with spacenorm_device_key set to `key`.

    Shared by process_spacenorm_devicekey_file() (static) and the dynamic
    config initial build / refresh loop's add-path.
    """
    new_args = copy.copy(args)
    new_args.spacenorm_device_key = key
    return new_args


def _spawn_detector(key, args_for_key, ctx):
    """Create an RTSP_Camera + detector_per_cam thread for `key` and record
    it in RTSP_Camera_dict / detector_registry.

    Shared by detect_multithreaded()'s initial spawn loop (static and
    dynamic) and dynamic_config_refresh_loop()'s add-path. `ctx` bundles
    model/imgsz/vis/yolo_lock/detect_csv_writer/detect_csv_writer_lock.
    """
    # RTSP_Camera.__init__() opens the stream synchronously and can block for
    # the full connect timeout, so mark the camera as not-yet-connected
    # before that call -- otherwise a camera stuck opening a stream has no
    # spacenorm_camera_status series at all yet, and is invisible on the
    # dashboard (the info/status join finds nothing to match) rather than
    # shown red.
    set_camera_status(key, STATUS_RTSP_UNREACHABLE)
    cam = RTSP_Camera(args_for_key, cctv_ID)
    RTSP_Camera_dict[key] = cam

    stop_event = threading.Event()
    detector_thread = threading.Thread(
        name=f"detector_per_cam[{key}]",
        target=detector_per_cam,
        args=(cam, key, ctx.model, ctx.imgsz, args_for_key, ctx.vis, ctx.yolo_lock, ctx.detect_csv_writer, ctx.detect_csv_writer_lock, stop_event)
    )
    detector_thread.daemon = True
    detector_thread.start()

    with registry_lock:
        detector_registry[key] = {'thread': detector_thread, 'stop_event': stop_event, 'cam': cam}

    logger.info(f"   Thread for {key} started..")


def _remove_detector(key, timeout=15.0):
    """Stop and remove the detector thread + RTSP_Camera for `key`, freeing
    the RTSP connection. No-op if `key` isn't currently registered.
    """
    with registry_lock:
        entry = detector_registry.pop(key, None)

    if entry is None:
        logger.warning(f"[{key}] _remove_detector() called but key is not registered -- nothing to do.")
        return

    entry['stop_event'].set()

    cam = RTSP_Camera_dict.pop(key, None)
    if cam is not None:
        cam.release()

    entry['thread'].join(timeout=timeout)
    if entry['thread'].is_alive():
        logger.warning(f"[{key}] detector_per_cam thread did not stop within {timeout}s.")

    with latest_detection_result_lock:
        latest_detection_result.pop(key, None)
    remove_camera_metrics(key)

    logger.info(f"[{key}] detector removed.")


def dynamic_config_refresh_loop(cfg, ctx):
    """Periodically re-fetch the dynamic sensors & CCTV configuration (see
    requirements §5) and apply any differences to the running detector
    threads: a new sensor/CCTV launches a new thread, a removed one removes
    its thread, and new roi_vertices are applied to the currently running
    thread without a restart. Also writes/uploads an ROI snapshot for every
    active sensor on every pass (requirement §7). Only started when
    cfg.config_method == "dynamic"; config_renew_period is meaningless in
    static method.
    """
    global previous_failed_keys
    retry_period_sec = 30

    while True:
        new_cfg, failed_statuses = fetch_dynamic_config(cfg)
        if new_cfg is None:
            logger.error(f"dynamic_config_refresh_loop: fetch failed -- retrying in {retry_period_sec}s")
            time.sleep(retry_period_sec)
            continue

        old_cfg = dict(cctv_ID)
        added, removed, changed = diff_configs(old_cfg, new_cfg)

        for key in removed:
            logger.info(f"[{key}] removed from dynamic config -- stopping detector")
            _remove_detector(key)
            cctv_ID.pop(key, None)

        for key in added:
            logger.info(f"[{key}] added to dynamic config -- starting detector")
            cctv_ID[key] = new_cfg[key]
            _publish_camera_info(key, new_cfg[key], "dynamic")
            _spawn_detector(key, _build_per_key_args(cfg, key), ctx)

        for key in changed:
            old_entry = old_cfg[key]
            new_entry = new_cfg[key]
            cctv_ID[key] = new_entry
            _publish_camera_info(key, new_entry, "dynamic")

            if requires_thread_restart(old_entry, new_entry) and key in RTSP_Camera_dict:
                logger.info(f"[{key}] uri/mqtt broker changed -- restarting detector thread")
                _remove_detector(key)
                _spawn_detector(key, _build_per_key_args(cfg, key), ctx)
            else:
                logger.info(f"[{key}] ROI/min_obj_size_ratio updated in place (no restart needed)")

        _publish_failed_statuses(failed_statuses, "dynamic")

        # A key that was failing validation last cycle and is failing again
        # (or has since succeeded, moving into new_cfg) stays as-is here --
        # only a key that's gone from BOTH this cycle's failures and new_cfg
        # has actually dropped out of the API response entirely, and needs
        # its dashboard row cleared rather than left stale.
        gone_failed_keys = previous_failed_keys - set(failed_statuses) - set(new_cfg)
        for key in gone_failed_keys:
            logger.info(f"[{key}] no longer present in dynamic config (was failing validation) -- clearing dashboard row")
            remove_camera_metrics(key)

        previous_failed_keys = set(failed_statuses)

        for key in list(cctv_ID.keys()):
            cam = RTSP_Camera_dict.get(key)
            if cam is not None and cam.isOpened():
                # Use new_cfg[key] (this cycle's freshly-fetched entry), not
                # cctv_ID[key] -- cctv_ID[key] is only overwritten for keys in
                # added/changed above, so a key whose only delta is
                # snapshot_update_required (not a _CHANGE_TRACKED_FIELDS
                # entry) would otherwise still read the stale flag.
                save_and_upload_snapshot(key, cam, new_cfg[key])

        with registry_lock:
            detector_threads_active.set(len(detector_registry))
        detector_threads_expected.set(len(cctv_ID))

        time.sleep(max(cfg.config_renew_period, 1) * 60)


def _start_dynamic_refresh_if_needed(config_method, args, ctx):
    if config_method == "dynamic":
        refresh_thread = threading.Thread(
            name="dynamic_config_refresh",
            target=dynamic_config_refresh_loop,
            args=(args, ctx),
            daemon=True
        )
        refresh_thread.start()
        logger.info("   dynamic_config_refresh thread started..")


def detect_multithreaded(ctx, args_dict):
    """Continuously capture images from multiple RTSP cameras and do object detection with a single YOLO model.
        - multithreaded version - ahnjw,2022.11.01

    # Arguments
      ctx: SimpleNamespace bundling model/imgsz/vis/yolo_lock/detect_csv_writer/detect_csv_writer_lock,
           shared with dynamic_config_refresh_loop() so newly-added sensors reuse the same YOLO model/lock/csv writer.
      args_dict: per-key argparse.Namespace copies (device key -> args), built either from
           process_spacenorm_devicekey_file() (static) or the initial dynamic config fetch (dynamic).
    """

    logger.info("Start detect_multithreaded()........")

    # Create a thread for each camera stream
    for key in args_dict: # ex. of key: 'B1F_Food'
        _spawn_detector(key, args_dict[key], ctx)

    # Start a watchdog thread to monitor the status of cam.read() for each camera stream and to release and re-open the stream when cam.read() is detected to be hung for a certain period of time.
    watchdog_thread = threading.Thread(
        target=rtsp_read_watchdog,
        args=(RTSP_Camera_dict,),
        daemon=True,
        name="rtsp_read_watchdog"
    )
    watchdog_thread.start()
    logger.info(f"   rtsp_read_watchdog thread started..")

    while True:
        time.sleep(120) # sleep for 120 seconds before checking thread status
        logger.info('='*20+' thread info '+'='*20)

        thread_count=0
        grab_img_thread_count = 0

        for t in threading.enumerate():
            logger.debug(f"thread {thread_count} : {t.name}")
            thread_count += 1
            if 'grab_img' in t.name:
                grab_img_thread_count += 1

        with registry_lock:
            num_keys = len(detector_registry) # live count -- changes over time in dynamic method

        logger.info(f"--> {grab_img_thread_count} grab_img threads running (num_keys = {num_keys})")
        logger.info(f"--> Total {thread_count} threads running")

        if num_keys != grab_img_thread_count:
            logger.warning(f"Number of grab_img threads ({grab_img_thread_count}) is different from number of keys ({num_keys})!!")

        logger.info("="*53)
        detector_threads_active.set(num_keys)
        detector_threads_expected.set(len(cctv_ID))

INITIAL_FETCH_BACKOFF_BASE_SEC = 5
INITIAL_FETCH_BACKOFF_MAX_SEC = 60


def _fetch_initial_dynamic_config(args):
    """Block until the initial dynamic sensors/CCTV config fetch succeeds.

    fetch_dynamic_config() returns (None, {}) on a transient failure (HTTP
    error, timeout, JSON error) -- its callers are documented to treat that
    as "retry", not fatal, and dynamic_config_refresh_loop already retries
    forever on a timer for every fetch AFTER the first one succeeds. This
    gives the first fetch the same tolerance via exponential backoff
    (capped) with jitter, instead of the previous sys.exit(1): that exit
    only killed this background thread, not the process (Flask/metrics
    stayed up), so a single transient gateway error at startup -- e.g. the
    gateway's DB connection pool briefly exhausted by many sites
    reconnecting at once -- left the container looking healthy to Swarm
    forever with zero detector threads and no way to recover on its own.
    The jitter spreads out retries across sites hitting the same transient
    failure together, rather than retrying in lockstep.
    """
    attempt = 0
    while True:
        dynamic_cfg, failed_statuses = fetch_dynamic_config(args)
        if dynamic_cfg is not None:
            return dynamic_cfg, failed_statuses
        delay = min(INITIAL_FETCH_BACKOFF_BASE_SEC * (2 ** attempt), INITIAL_FETCH_BACKOFF_MAX_SEC)
        delay *= random.uniform(0.8, 1.2)
        logger.error(f"initial dynamic config fetch failed -- retrying in {delay:.1f}s (attempt {attempt + 1})")
        time.sleep(delay)
        attempt += 1


def detector_YOLO_multithreaded(args):
    logger.info("detector_YOLO_multithreaded()...")

    if args.category_num <= 0:
        raise ValueError('ERROR: bad category_num (%d)!' % args.category_num)

    if not os.path.isfile(args.model):
        logger.error('ERROR: file (%s) not found!' % args.model)
        sys.exit(1)

    config_method = getattr(args, "config_method", "static")

    if config_method == "dynamic":
        dynamic_cfg, failed_statuses = _fetch_initial_dynamic_config(args)
        cctv_ID.update(dynamic_cfg)
        for key, entry in dynamic_cfg.items():
            _publish_camera_info(key, entry, "dynamic")
        _publish_failed_statuses(failed_statuses, "dynamic")
        previous_failed_keys.update(failed_statuses)
        args_dict = {key: _build_per_key_args(args, key) for key in dynamic_cfg}
    else:
        if not getattr(args, "spacenorm_devicekey_file", None):
            logger.error("args.spacenorm_devicekey_file must be set")
            sys.exit(1)
        args_dict = process_spacenorm_devicekey_file(args)

    for key in args_dict:
        spacenorm_key_list.append(key)
    logger.info(f"spacenorm_key_list = {spacenorm_key_list}")

    cls_dict = get_cls_dict(args.category_num)
    logger.debug(f"cls_dict = {cls_dict}")

    logger.info("Loading YOLO model...")
    model = create_yolo_model(args.model)
    imgsz = args.img_size

    vis = BBoxVisualization(cls_dict)
    global vis_global
    vis_global = vis
    global args_global
    args_global = args  # read-only use by the stationary-audit viewer routes

    with open(os.path.join(args.log_dir, "traceback.log"), "w") as error_log:
        try:
            if getattr(args, "record_detection_result", None):
                org_images_dir = os.path.join(args.record_detection_result_dir, "org")
                detected_images_dir = os.path.join(args.record_detection_result_dir, "detected")
                os.makedirs(org_images_dir, exist_ok=True)
                os.makedirs(detected_images_dir, exist_ok=True)
                detect_csv_path = os.path.join(args.record_detection_result_dir, "detect.csv")
                with open(detect_csv_path, "w", newline='') as detect_csv:
                    detect_csv_writer = csv.writer(detect_csv)
                    detect_csv_writer.writerow(['key', 'time', 'type', 'motion', 'conf', 'image'])
                    ctx = SimpleNamespace(model=model, imgsz=imgsz, vis=vis, yolo_lock=threading.Lock(),
                                          detect_csv_writer=detect_csv_writer, detect_csv_writer_lock=threading.Lock())
                    _start_dynamic_refresh_if_needed(config_method, args, ctx)
                    detect_multithreaded(ctx, args_dict)
            else:
                ctx = SimpleNamespace(model=model, imgsz=imgsz, vis=vis, yolo_lock=threading.Lock(),
                                      detect_csv_writer=None, detect_csv_writer_lock=None)
                _start_dynamic_refresh_if_needed(config_method, args, ctx)
                detect_multithreaded(ctx, args_dict)
        except Exception:
            traceback.print_exc()
            traceback.print_exc(file=error_log)


# construct cctv_ID from json configuration file to use legacy code
def init_cctv_data(cfg_filepath):
    global cctv_ID

    with open(cfg_filepath, "r") as fp:
        companies_cfg = json.load(fp)

        # companies_cfg['companies'] is a list of dictionaries
        # company is a dictionary with keys "company_name", "access_token", "refresh_token", "CCTV".
        for company in companies_cfg['companies']:
            company_name = company['company_name']
            access_token = company['access_token']
            refresh_token = company['refresh_token']

            for cctv in company['CCTV']:
                logger.debug(cctv)
                cctv_key = company_name + '_' + cctv # ex of cctv_key : "정양산업_B1F_food1"
                cctv_ID[cctv_key] = {} #{'device_id': None, 'uri': None, 'monitor_id': None, 'access_token': None, 'refresh_token': None, 'ROI': None, 'min_obj_size_ratio': None, 'mqtt_broker_addr': None, 'mqtt_broker_port': None}
                cctv_ID[cctv_key]['device_id'] = company['CCTV'][cctv]['device_id']
                cctv_ID[cctv_key]['company_name'] = company_name # needed for the spacenorm_camera_info metric
                cctv_ID[cctv_key]['uri'] = company['CCTV'][cctv]['uri']
                cctv_ID[cctv_key]['monitor_id'] = company['CCTV'][cctv]['monitor_id'] # FIXME: monitor_id가 없는 경우의 처리 필요
                cctv_ID[cctv_key]['access_token'] = access_token
                cctv_ID[cctv_key]['refresh_token'] = refresh_token
                if 'ROI' in company['CCTV'][cctv]:
                    cctv_ID[cctv_key]['ROI'] = company['CCTV'][cctv]['ROI'] # ex)) {'img_w': 1920, 'img_h': 1080, 'vertices': [[[38, 528], [391, 491], [159, 1062], [521, 1041]]]}
                if 'min_obj_size_ratio' in company['CCTV'][cctv]:
                    cctv_ID[cctv_key]['min_obj_size_ratio'] = company['CCTV'][cctv]['min_obj_size_ratio']

                if 'mqtt_broker_addr' in company['CCTV'][cctv]:
                    cctv_ID[cctv_key]['mqtt_broker_addr'] = company['CCTV'][cctv]['mqtt_broker_addr']
                if 'mqtt_broker_port' in company['CCTV'][cctv]:
                    cctv_ID[cctv_key]['mqtt_broker_port'] = company['CCTV'][cctv]['mqtt_broker_port']

                _publish_camera_info(cctv_key, cctv_ID[cctv_key], "static")

    # print(cctv_ID)
    # exit(0)
#=======================================================================================================

def main():
    global spacenorm_key_list, SPACENORM_DETECTION_PERIOD_SEC

    loader = SpacenormConfigLoader()
    cfg = loader.load()

    SPACENORM_DETECTION_PERIOD_SEC = cfg.detection_period

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(cfg.log_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info(f"package name: '{PKG_NAME}'")
    logger.info("\nLoaded configuration:")
    logger.info(cfg)

    start_metrics_server(METRICS_PORT)
    start_remote_write_sender(
        url=getattr(cfg, "prometheus_remote_write_url", None),
        enabled=getattr(cfg, "prometheus_remote_write_enabled", False),
    )

    if getattr(cfg, "config_method", "static") == "static":
        init_cctv_data(cfg.spacenorm_sensor_cfg_file)
    else:
        group_ids = [g['vision_node_id'] for g in cfg.user_groups]
        logger.info(f"cctv_configuration.config_method = 'dynamic' -- skipping static init_cctv_data(); "
                    f"sensors/CCTVs will be fetched from the vision_nodes API ({len(cfg.user_groups)} user group(s), vision_node_id={group_ids})")

    t1 = threading.Thread(name='detector_YOLO_multithreaded', target=detector_YOLO_multithreaded, args=(cfg,))
    t1.daemon = True
    t1.start()

    # The on-demand snapshot server (§4) always runs now -- it's fixed
    # infrastructure, not a feature flag like the old web_streaming_port.
    # Blocking here keeps the process alive, same role t1.join() used to
    # play in the non-web-streaming case.
    #
    # Binds 0.0.0.0, not a single auto-detected "default route" IP: this
    # port is reached by OTHER Swarm services (Prometheus/Grafana) over the
    # overlay network, which is a separate interface/IP from whatever a
    # UDP-connect-to-8.8.8.8 trick resolves as the "default" route inside a
    # multi-network container -- binding to one specific interface left the
    # overlay-network address completely unreachable (confirmed live: bound
    # to the bridge-network IP, connection refused from the overlay-network
    # IP Prometheus/Grafana actually use).
    logger.info(f"Snapshot server starting on 0.0.0.0:{SNAPSHOT_PORT}")
    app.run(host="0.0.0.0", port=SNAPSHOT_PORT, threaded=True, use_reloader=False)
        
if __name__ == '__main__':
    main()
