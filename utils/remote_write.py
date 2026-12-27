"""remote_write.py

Event-driven (push-based) metric reporting to Prometheus via the remote-write
API (/api/v1/write), as a supplement to the pull-based /metrics endpoint
(utils/metrics.py). Prometheus's scrape_interval (15s, monitoring/
prometheus.yml) silently loses any value change that happens between two
scrapes -- only the value present at the instant of the scrape survives.
Remote-write sidesteps polling entirely: each report event is pushed the
instant it happens, with its own timestamp, so no change is lost to
scrape-interval quantization.

Pushed under a SEPARATE metric name from the existing scraped Gauge in
metrics.py, because Prometheus auto-attaches job/instance labels to scraped
series but not to remote-write-ingested ones -- reusing the same metric name
would silently create two distinct series that both match the same
{camera=...} query and double-render on a dashboard panel.

Off by default everywhere (gated by cfg.prometheus_remote_write_enabled) so
sites are unaffected until their own config explicitly turns this on --
matches the project's staged per-site rollout convention
(docs/prometheus_grafana_monitoring_plan.md §7).
"""
import logging
import queue
import threading
import time

import requests
import snappy

from .prompb import remote_pb2, types_pb2

logger = logging.getLogger(__name__)

# Both spacenorm_obj_detection_<site> services and the spacenorm_monitoring
# stack's prometheus service already share the spacenorm_obj_detection_default
# overlay network (for scraping), so this Swarm DNS name resolves with no new
# network wiring.
DEFAULT_REMOTE_WRITE_URL = "http://spacenorm_monitoring_prometheus:9090/api/v1/write"
LIVE_METRIC_NAME = "spacenorm_occupancy_reported_live"

_QUEUE_MAXSIZE = 256
_POST_TIMEOUT_SEC = 2.0
_HEADERS = {
    "Content-Type": "application/x-protobuf",
    "Content-Encoding": "snappy",
    "X-Prometheus-Remote-Write-Version": "0.1.0",
}

_queue = None
_session = None
_url = None
_dropped_since_last_warn = 0
_drop_lock = threading.Lock()


def start_remote_write_sender(url=None, enabled=False):
    """Start the background sender thread. Call once at startup, after
    config is loaded.

    No-op when disabled -- push_occupancy_live() then also no-ops (it checks
    the module-level queue, which stays None), so call sites never need to
    check the flag themselves.
    """
    global _queue, _url, _session

    if not enabled:
        logger.info("Remote-write push disabled (cfg.prometheus_remote_write_enabled=false)")
        return

    _url = url or DEFAULT_REMOTE_WRITE_URL
    _queue = queue.Queue(maxsize=_QUEUE_MAXSIZE)
    _session = requests.Session()

    thread = threading.Thread(name="remote_write_sender", target=_sender_loop, daemon=True)
    thread.start()
    logger.info(f"Remote-write push enabled -- sending to {_url}")


def push_occupancy_live(camera, value, timestamp=None):
    """Enqueue one occupancy sample for push. Non-blocking: if the queue is
    full (sender can't keep up, or the target is unreachable), the oldest
    queued sample is dropped to make room. This path is a supplementary
    trend signal, not the system of record -- the MQTT publish and
    spacenorm_api report call made at the same point in the caller remain
    that, and are unaffected by drops here.
    """
    if _queue is None:  # disabled, or start_remote_write_sender() not called
        return

    sample = (camera, float(value), timestamp if timestamp is not None else time.time())

    try:
        _queue.put_nowait(sample)
    except queue.Full:
        try:
            _queue.get_nowait()  # drop oldest to make room
        except queue.Empty:
            pass
        try:
            _queue.put_nowait(sample)
        except queue.Full:
            pass
        _warn_dropped()


def _warn_dropped():
    global _dropped_since_last_warn
    with _drop_lock:
        _dropped_since_last_warn += 1
        if _dropped_since_last_warn == 1 or _dropped_since_last_warn % 50 == 0:
            logger.warning(f"remote_write: queue full, dropped {_dropped_since_last_warn} sample(s) so far")


def _build_payload(camera, value, timestamp):
    sample = types_pb2.Sample(value=value, timestamp=int(timestamp * 1000))
    series = types_pb2.TimeSeries(
        labels=[
            types_pb2.Label(name="__name__", value=LIVE_METRIC_NAME),
            types_pb2.Label(name="camera", value=camera),
        ],
        samples=[sample],
    )
    write_request = remote_pb2.WriteRequest(timeseries=[series])
    return snappy.compress(write_request.SerializeToString())


def _sender_loop():
    while True:
        camera, value, timestamp = _queue.get()
        try:
            payload = _build_payload(camera, value, timestamp)
            resp = _session.post(_url, data=payload, headers=_HEADERS, timeout=_POST_TIMEOUT_SEC)
            if resp.status_code not in (200, 204):
                logger.warning(f"remote_write: POST to {_url} returned {resp.status_code}: {resp.text[:200]}")
        except requests.exceptions.RequestException as e:
            logger.warning(f"remote_write: POST to {_url} failed: {e}")
        except Exception:
            logger.exception("remote_write: unexpected error building/sending payload")
