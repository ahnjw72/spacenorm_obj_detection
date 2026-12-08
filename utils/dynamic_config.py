"""dynamic_config.py

Translates the vision_nodes API response (the "dynamic" sensors & CCTV
configuration method) into the same cctv_ID[key]-shaped dicts that the
"static" method builds in spacenorm_obj_detection.init_cctv_data(), so the
rest of the detection pipeline (detector_per_cam(), RTSP_Camera,
remove_outside_ROI(), report_via_mqtt()) is reused unchanged.
"""
import json
import logging
import threading
import time
import urllib.parse

import cv2
import requests

from .vision_node_api import VisionNodeAPI
from .metrics import dynamic_config_last_fetch_timestamp, dynamic_config_sensors_active

logger = logging.getLogger(__name__)

# Temporary hardcoded RTSP credential candidates (requirement 6): the API
# does not yet return per-CCTV ID/PASSWORD, so a dynamic-method CCTV whose
# private_url carries no credentials is probed against this known
# fleet-wide set (2 usernames x 2 passwords) until a per-camera credential
# API is available. Order tries the previous single hardcoded default
# first, so already-working cameras resolve on the first probe.
RTSP_CREDENTIAL_CANDIDATES = [
    ('space', 'spacenorm12!@#'),
    ('admin', 'spacenorm12!@#'),
    ('space', 'Qwert12#'),
    ('admin', 'Qwert12#'),
]

# Bound on each individual probe connection attempt -- keeps a fully
# unreachable camera from stalling the whole dynamic-config refresh cycle
# for 4x the default (much longer) FFmpeg RTSP connect timeout.
RTSP_PROBE_TIMEOUT_MS = 5000

# The most recent raw vision_nodes API response(s) fetch_dynamic_config()
# received, one entry per user group, unfiltered by the validation pipeline
# below -- backs the /dynamic_config debug endpoint (the "Show CCTV config"
# Fleet Overview button), which re-serves exactly what the API last sent
# rather than a derived view. Replaced wholesale on every cycle that fetches
# at least one group successfully -- a group that stops being returned drops
# out instead of lingering from a stale previous cycle. A cycle where EVERY
# group fails to even reach the API (data is None for all of them) leaves
# this cache untouched, same "retry next period" tolerance
# fetch_dynamic_config()'s None return documents for its callers -- a
# transient outage should leave the last known-good snapshot visible rather
# than going blank.
_last_raw_responses = []
_last_raw_responses_lock = threading.Lock()

# key -> (username, password) resolved once per process lifetime. Avoids
# re-probing (and re-authenticating against the NVR) every refresh cycle
# once a working combination is found; a camera not yet in this cache is
# retried on the next refresh.
_resolved_rtsp_credentials = {}

# cctv_ID fields that affect a running detector thread's behavior; a change
# in any of these (see diff_configs()) means the entry counts as "changed".
_CHANGE_TRACKED_FIELDS = ('ROI', 'min_obj_size_ratio', 'mqtt_broker_addr', 'mqtt_broker_port', 'uri')

# Of _CHANGE_TRACKED_FIELDS, only these are fixed at thread-start time (the
# RTSP connection / MQTT client are created once in detector_per_cam()), so
# only a change in one of these requires stopping and respawning the
# detector thread. ROI / min_obj_size_ratio changes are picked up for free
# since detector_per_cam() re-reads cctv_ID[key] every loop iteration.
_RESTART_REQUIRED_FIELDS = ('uri', 'mqtt_broker_addr', 'mqtt_broker_port')

# Fixed, bounded set of status categories fetch_dynamic_config() reports for
# every sensor it sees -- not just the ones that became a runnable cctv_ID
# entry. The CCTV configuration dashboard colors/filters on this label, so
# it stays a small enum rather than a free-text message (an unbounded label
# value is a Prometheus cardinality hazard). Human-readable detail for a
# given failure goes in the log line next to each status assignment below;
# STATUS_CONNECTED is assigned elsewhere, once the detector thread actually
# has a frame (see spacenorm_obj_detection.py's set_camera_status() calls).
STATUS_CONNECTED = 'connected'
STATUS_RTSP_UNREACHABLE = 'rtsp_unreachable'
STATUS_CREDENTIAL_UNRESOLVED = 'credential_unresolved'
STATUS_NO_PRIVATE_URL = 'no_private_url'
STATUS_UNKNOWN_CCTV_ID = 'unknown_cctv_id'
STATUS_VISION_NODE_NOT_FOUND = 'vision_node_not_found'
STATUS_EXCLUDED_TEST_FILTER = 'excluded_test_filter'
STATUS_EXCLUDED_COMPANY = 'excluded_company'


def get_last_raw_responses():
    """Return the most recent raw vision_nodes API response(s) fetch_dynamic_config()
    received, one dict per user group: {'user_group_index', 'vision_node_id',
    'fetched_at', 'response'}. `response` is exactly the parsed JSON
    fetch_sync_data() returned for that group -- not cctv_ID-shaped, not
    filtered by the validation pipeline (requirement: show the whole API
    response, failures and all).

    Empty list before the first successful fetch, or for a static-method
    site (dynamic_config_refresh_loop never runs). Otherwise reflects the
    last cycle that had at least one group succeed -- see the
    _last_raw_responses comment above for the total-outage carry-over
    behavior.
    """
    with _last_raw_responses_lock:
        return list(_last_raw_responses)


def inject_rtsp_credentials(url, username, password):
    """Embed the given RTSP credentials into a credential-less private_url.

    Most RTSP backends (and the FFmpeg/GStreamer paths used by
    open_rtsp_universal() in utils/cctv_camera.py) only use embedded userinfo
    if the server issues an auth challenge, so this should be harmless for
    cameras that don't require authentication -- but that assumption should
    be confirmed against this project's actual camera fleet during testing.
    """
    parsed = urllib.parse.urlsplit(url)
    if parsed.username: # URL already carries credentials -- do not override
        return url

    netloc = parsed.hostname or ''
    if parsed.port:
        netloc = f"{netloc}:{parsed.port}"
    userinfo = f"{urllib.parse.quote(username, safe='')}:{urllib.parse.quote(password, safe='')}"
    netloc = f"{userinfo}@{netloc}"

    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def resolve_rtsp_uri(key, private_url, candidates=RTSP_CREDENTIAL_CANDIDATES, timeout_ms=RTSP_PROBE_TIMEOUT_MS):
    """Return a connect-ready RTSP URI for private_url.

    If private_url already carries its own credentials (the eventual,
    per-camera-correct API shape), it is returned unchanged -- no probing.
    Otherwise, probes `candidates` in order with a short-timeout
    cv2.VideoCapture open (the same FFmpeg backend open_rtsp_universal()
    already falls back to), caches the first one that authenticates against
    `key`, and reuses that cached combination on every later call instead of
    re-probing. If every candidate fails, returns None so the caller can
    decide how to handle an unresolved camera (callers should retry on the
    next refresh rather than caching a failure).
    """
    parsed = urllib.parse.urlsplit(private_url)
    if parsed.username:
        return private_url

    cached = _resolved_rtsp_credentials.get(key)
    if cached is not None:
        return inject_rtsp_credentials(private_url, *cached)

    for username, password in candidates:
        candidate_uri = inject_rtsp_credentials(private_url, username, password)
        cap = cv2.VideoCapture(candidate_uri, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])
        opened = cap.isOpened()
        cap.release()
        if opened:
            logger.info(f"[{key}] RTSP credential probe: resolved username='{username}'")
            _resolved_rtsp_credentials[key] = (username, password)
            return candidate_uri

    logger.warning(f"[{key}] RTSP credential probe: none of the {len(candidates)} "
                   "candidate credentials authenticated -- will retry next refresh cycle")
    return None


def _base_cctv_key(company_name, cctv):
    """The "<company_name>_<desc-or-id>" key shape shared by build_cctv_entry()
    and _best_effort_key() -- factored out so collision detection
    (_find_colliding_base_keys()) and both key-builders derive the exact same
    string for a given (company_name, cctv) pair.
    """
    return f"{company_name}_{cctv['desc']}" if cctv.get('desc') else f"{company_name}_{cctv['id']}"


def _find_colliding_base_keys(parsed_groups):
    """Return the set of base keys (see _base_cctv_key()) that more than one
    DISTINCT cctv id maps to across the whole site this fetch cycle -- e.g.
    two different cctvs under the same company sharing an identical desc
    (observed: two "정양산업" cctvs both desc'd "cym_rnd@abc.com"). Without
    disambiguation, build_cctv_entry()/_best_effort_key() would compute the
    identical key for both, and result[key]/statuses[key] = entry silently
    drops all but the last one processed -- the dropped camera never gets a
    detector thread or a snapshot upload, with nothing in the logs to say why.

    `parsed_groups` is the list of (user_group_index, access_token,
    vision_node_id, sensors, cctvs_by_id, company_name_by_node,
    group_vision_node_ids) tuples fetch_dynamic_config() has already
    structurally parsed -- this is a read-only pass over that same data
    before any entry is built, so build_cctv_entry() can disambiguate the key
    (and therefore the resolve_rtsp_uri() credential-cache key, which is
    keyed by the same string) from the start rather than discovering the
    collision only after one camera's cache entry has already leaked into
    the other's lookup.
    """
    cctv_ids_by_base_key = {}
    for _, _, _, sensors, cctvs_by_id, company_name_by_node, group_vision_node_ids in parsed_groups:
        for sensor in sensors:
            sensor_node_id = sensor.get('vision_node_id')
            if sensor_node_id not in group_vision_node_ids:
                continue
            company_name = company_name_by_node.get(sensor_node_id)
            cctv = cctvs_by_id.get(sensor.get('cctv_id'))
            if company_name is None or cctv is None:
                continue
            base_key = _base_cctv_key(company_name, cctv)
            cctv_ids_by_base_key.setdefault(base_key, set()).add(cctv['id'])

    return {key for key, ids in cctv_ids_by_base_key.items() if len(ids) > 1}


def _best_effort_key(company_name, cctv, sensor, collision_base_keys=()):
    """Return a dashboard row key for a sensor that failed validation before
    build_cctv_entry() could run, using the same "<company_name>_<desc-or-id>"
    scheme when enough data resolved to use it -- so a camera that starts out
    failing and later succeeds keeps the same row instead of appearing twice.
    Degrades to a sensor-identified placeholder when company_name and/or cctv
    themselves are what's missing (unknown_cctv_id / vision_node_not_found),
    in which case the key necessarily changes once the sensor resolves.

    `collision_base_keys` disambiguates the same way build_cctv_entry() does
    (see _find_colliding_base_keys()) -- two different cctvs that fail
    validation under the identical company+desc would otherwise silently
    overwrite each other's status row too.
    """
    company = company_name or f"vn{sensor.get('vision_node_id', 'unknown')}"
    if cctv is None:
        return f"{company}_sensor{sensor.get('device_id', sensor.get('sensor_id', 'unknown'))}"
    base_key = _base_cctv_key(company, cctv)
    return f"{base_key}_{cctv['id']}" if base_key in collision_base_keys else base_key


def _parse_excluded_companies(raw):
    """Parse cfg.excluded_companies into {company_name: allow_list}, where
    allow_list is the list of cctv 'id' values exempted from the company's
    exclusion -- an empty list means no exemptions (every CCTV of that
    company stays excluded).

    `raw` is a {company_name: [...]} dict as stored in the JSON config.
    """
    return {company_name: list(allow_list or []) for company_name, allow_list in (raw or {}).items()}


def _status_info_fields(sensor, company_name, user_group_index):
    """Best-effort spacenorm_camera_info fields for a sensor that failed
    validation before build_cctv_entry() -- whatever the sensor record
    itself carries, independent of how far parsing got. Shaped to match
    what _publish_camera_info() in spacenorm_obj_detection.py reads off a
    cctv_ID-style entry, so it can be reused unchanged for failure rows.
    """
    return {
        'device_id': sensor.get('device_id'),
        'company_name': company_name or '',
        'user_group_index': user_group_index,
        'vision_node_id': sensor.get('vision_node_id'),
    }


def build_cctv_entry(company_name, sensor, cctv, access_token, user_group_index, collision_base_keys=()):
    """Build one cctv_ID[key]-shaped dict from a (sensor, cctv) pair.

    key is constructed as "<company_name>_<desc>" (requirement 9), falling
    back to "<company_name>_<cctv_id>" when desc is empty -- some sites'
    cctvs all have desc="" (e.g. every 대영빌딩 camera observed), which
    otherwise collapses every one of that company's cameras onto the same
    key and silently drops all but the last one processed (result[key] =
    entry overwrites).

    That same collapse can also happen with a non-empty desc, when two
    different cctvs under the same company happen to share an identical
    desc (observed: two "정양산업" test cameras both desc'd
    "cym_rnd@abc.com"). `collision_base_keys` is the
    _find_colliding_base_keys() result fetch_dynamic_config() computes
    across the whole site before building any entry; when this cctv's base
    key is in that set, its guaranteed-unique cctv['id'] is appended to
    disambiguate it from the other cctv(s) sharing the same base key.

    Returns (key, None) when private_url has no embedded credentials and
    none of the RTSP_CREDENTIAL_CANDIDATES authenticated -- the caller
    should skip adding this camera this cycle and let it retry next refresh,
    rather than configuring a URI already known not to work.
    """
    base_key = _base_cctv_key(company_name, cctv)
    key = f"{base_key}_{cctv['id']}" if base_key in collision_base_keys else base_key

    uri = resolve_rtsp_uri(key, cctv['private_url'])
    if uri is None:
        return key, None

    entry = {
        'id': cctv['id'], # needed by save_and_upload_snapshot() to request a presigned snapshot upload URL
        'device_id': sensor['device_id'],
        'company_name': company_name, # needed for the spacenorm_camera_info metric
        'uri': uri,
        'access_token': access_token,
        'refresh_token': None, # unused by Gateway.__init__ -- see utils/gateway_api.py
        'snapshot_url': cctv.get('snapshot_url'),
        'snapshot_update_required': bool(cctv.get('snapshot_update_required')),
        # Hierarchy fields for the spacenorm_camera_info metric -- lets
        # Grafana show the user_groups -> vision_nodes -> CCTVs hierarchy
        # defined in the overrides json file, not just a flat camera list.
        'user_group_index': user_group_index,
        'vision_node_id': sensor.get('vision_node_id'),
    }

    roi_vertices_raw = cctv.get('roi_vertices')
    if roi_vertices_raw:
        # API vertices are ratios in [0,1], already sorted counter-clockwise
        # (requirement 4), so img_w=img_h=1 makes remove_outside_ROI()'s
        # pixel-normalization a no-op and vertices_sorted=1 skips
        # make_counterclockwise().
        entry['ROI'] = {
            'img_w': 1,
            'img_h': 1,
            'vertices': json.loads(roi_vertices_raw),
            'vertices_sorted': 1,
        }

    min_obj_size_ratio = cctv.get('min_obj_size_ratio')
    if min_obj_size_ratio is not None:
        entry['min_obj_size_ratio'] = float(min_obj_size_ratio)

    mqtt_broker_addr = sensor.get('mqtt_broker_addr')
    mqtt_broker_port = sensor.get('mqtt_broker_port')
    if mqtt_broker_addr and mqtt_broker_port:
        entry['mqtt_broker_addr'] = mqtt_broker_addr
        entry['mqtt_broker_port'] = mqtt_broker_port

    return key, entry


def fetch_dynamic_config(cfg):
    """Fetch and parse the dynamic sensors & CCTV configuration for the site,
    merging results across every {access_token, vision_node_id} user group
    in cfg.user_groups -- a site can serve multiple user groups, each its
    own account/token with its own set of vision nodes.

    A group that fails to fetch or parse is logged and skipped; the site
    continues with whichever groups succeeded rather than losing all
    coverage because one group's token or network had an issue. Returns
    (None, {}) only when every group failed (nothing to merge) or
    cfg.user_groups is empty -- callers should treat a None first element as
    "retry next period".

    Returns (result, statuses): `result` is {key: entry} for every sensor
    that became a runnable cctv_ID entry, unchanged from before this
    function also tracked failures. `statuses` is {key: (status, info_fields)}
    for every OTHER sensor seen this fetch that didn't make it into `result`
    -- a company in cfg.excluded_companies (and not in that company's
    allow_list, if one is set), excluded by the test_device_ids
    dev filter, an unresolvable cctv_id, a missing private_url, an
    unresolvable vision_node, or an RTSP credential probe that exhausted
    every candidate. This is what lets the
    CCTV configuration dashboard show every sensor the VisionNode API maps
    to this deployment, not just the ones currently running, with a cause
    for each one that isn't.

    Runs in two passes over the fetched groups rather than one: a first pass
    fetches and structurally parses each group's response (sensors/cctvs/
    vision_nodes), then _find_colliding_base_keys() scans the parsed data for
    cctvs that would otherwise compute an identical key (see
    build_cctv_entry()), and only then does the second pass actually build
    entries/statuses, with that collision set available to disambiguate from
    the start. This ordering matters: build_cctv_entry() feeds its key into
    resolve_rtsp_uri()'s credential cache, so discovering a collision only
    after one cctv's entry is already built would mean its cached
    credentials could leak into the other cctv's lookup first.
    """
    if not cfg.user_groups:
        logger.warning("cfg.user_groups is empty -- nothing to fetch in dynamic config method")
        return None, {}

    test_device_ids = getattr(cfg, 'test_device_ids', None)
    excluded_companies = _parse_excluded_companies(getattr(cfg, 'excluded_companies', None))
    result = {}
    statuses = {}
    raw_responses_this_cycle = []
    any_group_succeeded = False
    parsed_groups = []

    for user_group_index, group in enumerate(cfg.user_groups):
        access_token = group['access_token']
        vision_node_id = group['vision_node_id']
        # vision_node_id may be a single id or a list of ids (see
        # VisionNodeAPI.fetch_sync_data); normalize to a list once so the
        # membership check below is the same either way.
        group_vision_node_ids = vision_node_id if isinstance(vision_node_id, (list, tuple)) else [vision_node_id]

        api = VisionNodeAPI(access_token)
        data = api.fetch_sync_data(vision_node_id)
        if data is None:
            logger.warning(f"user group with vision_node_id {vision_node_id} failed to fetch -- skipping this group")
            continue

        # Captured before parsing below, so the raw response is still
        # available for the debug endpoint even if parsing this group fails.
        raw_responses_this_cycle.append({
            'user_group_index': user_group_index,
            'vision_node_id': vision_node_id,
            'fetched_at': time.time(),
            'response': data,
        })

        try:
            sensors = data.get('sensors', [])
            cctvs_by_id = {cctv['id']: cctv for cctv in data.get('cctvs', [])}
            # Each vision_node carries its own name, and a multi-id fetch can
            # span multiple companies (e.g. ids=[1,8,9] -> 3 different
            # companies) -- so every sensor's company_name must be looked up
            # by its OWN vision_node_id, not a single shared value. The
            # response's top-level data['company_name'] only ever reflects
            # one node and would mislabel every other node's sensors.
            company_name_by_node = {n['id']: n['name'] for n in data.get('vision_nodes', [])}
            # security_regions is deliberately ignored (requirement 10).
        except (KeyError, TypeError, ValueError) as e:
            logger.error(f"Failed to parse vision_nodes sync_data response for group with vision_node_id {vision_node_id}: {e}")
            continue

        parsed_groups.append((user_group_index, access_token, vision_node_id,
                               sensors, cctvs_by_id, company_name_by_node, group_vision_node_ids))

    if raw_responses_this_cycle:
        with _last_raw_responses_lock:
            _last_raw_responses[:] = raw_responses_this_cycle

    if not parsed_groups:
        return None, {}

    collision_base_keys = _find_colliding_base_keys(parsed_groups)

    for (user_group_index, access_token, vision_node_id,
         sensors, cctvs_by_id, company_name_by_node, group_vision_node_ids) in parsed_groups:
        try:
            for sensor in sensors:
                sensor_node_id = sensor.get('vision_node_id')
                if sensor_node_id not in group_vision_node_ids:
                    continue # belongs to a vision node not in this group's configured list -- not in this deployment's scope at all, not even a failure row

                company_name = company_name_by_node.get(sensor_node_id)
                sensor_cctv_id = sensor.get('cctv_id')
                cctv = cctvs_by_id.get(sensor_cctv_id)

                if company_name in excluded_companies:
                    allow_list = excluded_companies[company_name]
                    if sensor_cctv_id not in allow_list:
                        key = _best_effort_key(company_name, cctv, sensor, collision_base_keys)
                        statuses[key] = (STATUS_EXCLUDED_COMPANY, _status_info_fields(sensor, company_name, user_group_index))
                        continue

                if test_device_ids and sensor['device_id'] not in test_device_ids:
                    key = _best_effort_key(company_name, cctv, sensor, collision_base_keys)
                    statuses[key] = (STATUS_EXCLUDED_TEST_FILTER, _status_info_fields(sensor, company_name, user_group_index))
                    continue

                if cctv is None:
                    logger.warning(f"sensor {sensor.get('sensor_id')} references unknown cctv_id {sensor.get('cctv_id')} -- marking unknown_cctv_id")
                    key = _best_effort_key(company_name, None, sensor, collision_base_keys)
                    statuses[key] = (STATUS_UNKNOWN_CCTV_ID, _status_info_fields(sensor, company_name, user_group_index))
                    continue

                if not cctv.get('private_url'):
                    logger.warning(f"sensor {sensor.get('sensor_id')} / cctv {cctv.get('id')} has no private_url -- marking no_private_url")
                    key = _best_effort_key(company_name, cctv, sensor, collision_base_keys)
                    statuses[key] = (STATUS_NO_PRIVATE_URL, _status_info_fields(sensor, company_name, user_group_index))
                    continue

                if company_name is None:
                    logger.warning(f"sensor {sensor.get('sensor_id')} references vision_node_id {sensor_node_id} not present in vision_nodes list -- marking vision_node_not_found")
                    key = _best_effort_key(None, cctv, sensor, collision_base_keys)
                    statuses[key] = (STATUS_VISION_NODE_NOT_FOUND, _status_info_fields(sensor, None, user_group_index))
                    continue

                key, entry = build_cctv_entry(company_name, sensor, cctv, access_token, user_group_index, collision_base_keys)
                if entry is None:
                    # RTSP credential probe exhausted all candidates -- retry next refresh
                    statuses[key] = (STATUS_CREDENTIAL_UNRESOLVED, _status_info_fields(sensor, company_name, user_group_index))
                    continue
                result[key] = entry

            any_group_succeeded = True
        except (KeyError, TypeError, ValueError) as e:
            logger.error(f"Failed to parse vision_nodes sync_data response for group with vision_node_id {vision_node_id}: {e}")
            continue

    if not any_group_succeeded:
        return None, {}

    dynamic_config_last_fetch_timestamp.set(time.time())
    dynamic_config_sensors_active.set(len(result))
    return result, statuses


def diff_configs(old, new):
    """Compare two {key: cctv_entry} maps.

    Returns (added_keys, removed_keys, changed_keys) where "changed" means
    one of the detection-affecting fields (_CHANGE_TRACKED_FIELDS) differs
    from the previous fetch.
    """
    old_keys = set(old.keys())
    new_keys = set(new.keys())

    added = new_keys - old_keys
    removed = old_keys - new_keys

    changed = set()
    for key in (old_keys & new_keys):
        old_entry = old[key]
        new_entry = new[key]
        if any(old_entry.get(field) != new_entry.get(field) for field in _CHANGE_TRACKED_FIELDS):
            changed.add(key)

    return added, removed, changed


def requires_thread_restart(old_entry, new_entry):
    """Whether moving from old_entry to new_entry requires stopping and
    respawning the detector thread (vs. an in-place cctv_ID[key] update)."""
    return any(old_entry.get(field) != new_entry.get(field) for field in _RESTART_REQUIRED_FIELDS)


def save_and_upload_snapshot(key, cam, cctv_entry):
    """Upload the raw (no ROI overlay) current frame to a freshly-acquired
    presigned upload URL whenever the API has flagged this camera's
    snapshot as needing a refresh (snapshot_update_required=True), every
    refresh cycle for as long as the flag reads True.

    cctv_entry['snapshot_url'] plays no role in this upload -- it is solely
    where other apps read back the already-uploaded snapshot from. The
    presigned URL to PUT to is instead obtained per-upload via POST to
    /cctvs/<cctv_entry['id']>/snapshot_upload_url, since a presigned URL is
    single-use/short-lived and must not be cached across refresh cycles.

    This snapshot is for the spacenorm central admin to see the camera's
    bare framing and pick ROI coordinates herself -- an ROI overlay would
    defeat that purpose, and the ROI-overlaid view is already available on
    the Grafana monitoring page. Nothing is written to local disk.
    """
    if not cctv_entry.get('snapshot_update_required'):
        return

    cctv_id = cctv_entry['id']
    upload_url_endpoint = f"{VisionNodeAPI.server_url_base}/cctvs/{cctv_id}/snapshot_upload_url"
    headers = {
        'Authorization': "Bearer " + cctv_entry['access_token'],
        'Accept': 'application/json',
    }

    try:
        r = requests.post(upload_url_endpoint, headers=headers, timeout=10)
        r.raise_for_status()
        presigned_url = r.json()['presigned_url']
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        logger.warning(f"[{key}] failed to acquire snapshot presigned_url from {upload_url_endpoint}: {e}")
        return

    img = cam.read()
    if img is None:
        logger.warning(f"[{key}] could not read a frame for snapshot -- skipping")
        return

    ok, encoded = cv2.imencode('.jpg', img)
    if not ok:
        logger.error(f"[{key}] failed to JPEG-encode frame for snapshot -- skipping")
        return

    try:
        r = requests.put(presigned_url, data=encoded.tobytes(), timeout=10)
        r.raise_for_status()
        logger.info(f"[{key}] snapshot uploaded for cctv {cctv_id}")
    except requests.exceptions.RequestException as e:
        logger.error(f"[{key}] failed to upload snapshot for cctv {cctv_id}: {e}")
