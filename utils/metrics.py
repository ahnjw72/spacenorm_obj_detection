"""metrics.py

Central definitions for every spacenorm_obj_detection Prometheus metric.
Kept in one module (rather than defined inline in spacenorm_obj_detection.py)
so utils/cctv_camera.py and utils/dynamic_config.py can update them too,
without a circular import on the main script. See
docs/prometheus_grafana_monitoring_plan.md for the full rationale per metric.
"""
import logging
import threading

from prometheus_client import Gauge, Counter, start_http_server

logger = logging.getLogger(__name__)

detector_threads_active = Gauge(
    'spacenorm_detector_threads_active', 'Live detector thread count')
detector_threads_expected = Gauge(
    'spacenorm_detector_threads_expected', 'Expected sensor count from config')

camera_last_frame_timestamp = Gauge(
    'spacenorm_camera_last_frame_timestamp', 'Epoch of last successfully grabbed frame', ['camera'])
camera_reconnect_attempts_total = Counter(
    'spacenorm_camera_reconnect_attempts_total', 'Cumulative RTSP (re)connect attempts', ['camera'])
occupancy_reported = Gauge(
    'spacenorm_occupancy_reported',
    'num_detected_boxes value at the last occupancy report (MQTT/API), per camera', ['camera'])
mqtt_connected = Gauge(
    'spacenorm_mqtt_connected', 'Per-camera MQTT client connection state (0/1)', ['camera'])

# Sliding-window mean of the wall-clock gap between successive detection-loop
# passes (detector_per_cam()'s duration_betn_read_calls), updated every
# iteration over the last 5 samples. Compared in Grafana against
# detection_period_configured_seconds to check whether the loop is keeping
# up with cfg.detection_period.
detection_interval_seconds = Gauge(
    'spacenorm_detection_interval_seconds',
    'Mean interval between the last 5 detection-loop passes, in seconds', ['camera'])
detection_period_configured_seconds = Gauge(
    'spacenorm_detection_period_configured_seconds',
    'Configured target interval between detection-loop passes (cfg.detection_period)', ['camera'])

dynamic_config_last_fetch_timestamp = Gauge(
    'spacenorm_dynamic_config_last_fetch_timestamp',
    'Epoch of last successful dynamic config fetch (dynamic method only)')
dynamic_config_sensors_active = Gauge(
    'spacenorm_dynamic_config_sensors_active',
    'Sensor count from the last successful dynamic config fetch (dynamic method only)')

# "info metric" pattern (same idea as kube_pod_info): value is always 1, the
# labels carry the data. Deliberately excludes access_token/refresh_token and
# the raw uri/private_url -- the dynamic-mode RTSP URI embeds hardcoded
# credentials, and a label is plaintext in both the scrape endpoint and
# Prometheus's own storage. See docs/prometheus_grafana_monitoring_plan.md §2.
camera_info = Gauge(
    'spacenorm_camera_info', 'CCTV configuration info (value always 1)',
    ['camera', 'device_id', 'company_name', 'config_method', 'monitor_id',
     'mqtt_broker_addr', 'mqtt_broker_port', 'min_obj_size_ratio', 'has_roi',
     'user_group_index', 'vision_node_id'])

# camera_info's label set can change over time for a given camera (dynamic
# mode: ROI added, mqtt broker changed, etc.). A Gauge has no "upsert
# replacing the old label combination" primitive, so a naive
# camera_info.labels(...).set(1) on every update would leave the previous
# label combination registered forever. This cache tracks the currently
# registered label tuple per camera so set_camera_info() can remove() the
# stale one before registering the new one.
_camera_info_label_cache = {}
_camera_info_lock = threading.Lock()

# Overall per-camera status, covering both config-validation outcomes (e.g.
# a dynamic-mode sensor whose cctv_id doesn't resolve, or whose RTSP
# credentials can't be probed) and runtime RTSP connectivity -- the full set
# of reasons a camera can be something other than "working", as one value
# per camera at a time. `status` is a small fixed enum (see
# utils/dynamic_config.py's STATUS_* constants), not a free-text message, so
# this stays an "info metric" with bounded cardinality regardless of fleet
# size -- same pattern as camera_info above, and the same remove-stale-label
# problem, since only one status is ever current for a given camera.
camera_status = Gauge(
    'spacenorm_camera_status', 'Current status category for this camera (value always 1)',
    ['camera', 'status'])

_camera_status_label_cache = {}
_camera_status_lock = threading.Lock()


def start_metrics_server(port):
    """Start the Prometheus HTTP exposition server. Call once at startup."""
    start_http_server(port)
    logger.info(f"Prometheus metrics server started on :{port}")


def set_camera_info(camera, device_id, company_name, config_method, monitor_id,
                     mqtt_broker_addr, mqtt_broker_port, min_obj_size_ratio, has_roi,
                     user_group_index=None, vision_node_id=None):
    label_values = (
        camera,
        str(device_id or ''),
        str(company_name or ''),
        str(config_method or ''),
        str(monitor_id or ''),
        str(mqtt_broker_addr or ''),
        str(mqtt_broker_port or ''),
        str(min_obj_size_ratio or ''),
        str(bool(has_roi)),
        str(user_group_index) if user_group_index is not None else '',
        str(vision_node_id) if vision_node_id is not None else '',
    )
    with _camera_info_lock:
        previous = _camera_info_label_cache.get(camera)
        if previous is not None and previous != label_values:
            camera_info.remove(*previous)
        camera_info.labels(*label_values).set(1)
        _camera_info_label_cache[camera] = label_values


def remove_camera_info(camera):
    with _camera_info_lock:
        previous = _camera_info_label_cache.pop(camera, None)
        if previous is not None:
            camera_info.remove(*previous)


def set_camera_status(camera, status):
    with _camera_status_lock:
        previous = _camera_status_label_cache.get(camera)
        if previous is not None and previous != status:
            camera_status.remove(camera, previous)
        camera_status.labels(camera=camera, status=status).set(1)
        _camera_status_label_cache[camera] = status


def remove_camera_status(camera):
    with _camera_status_lock:
        previous = _camera_status_label_cache.pop(camera, None)
        if previous is not None:
            camera_status.remove(camera, previous)


def remove_camera_metrics(camera):
    """Drop every per-camera label series for `camera`. Call when a sensor
    is removed in dynamic mode, so stale series don't linger forever."""
    remove_camera_info(camera)
    remove_camera_status(camera)
    for metric in (camera_last_frame_timestamp,
                   camera_reconnect_attempts_total, occupancy_reported, mqtt_connected,
                   detection_interval_seconds, detection_period_configured_seconds):
        try:
            metric.remove(camera)
        except KeyError:
            pass
