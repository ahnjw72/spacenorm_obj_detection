"""Unit tests for utils/dynamic_config.py.

Run from the repo root with:
    python3 -m unittest discover -s tests -t .

No network, RTSP, or filesystem access happens in these tests -- every
external dependency (VisionNodeAPI, cv2.VideoCapture, cv2.imencode,
requests.put) is mocked.
"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open, patch

import requests

# Make the project's top-level `utils` package importable when this file is
# run directly or via `python -m unittest discover` from the repo root --
# same pattern already used by scripts/cctv/monitor_detection_result/.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils import dynamic_config as dc


def make_sensor(sensor_id=1, device_id='dev1', vision_node_id=10, cctv_id=100, **extra):
    sensor = {
        'sensor_id': sensor_id,
        'device_id': device_id,
        'vision_node_id': vision_node_id,
        'cctv_id': cctv_id,
    }
    sensor.update(extra)
    return sensor


def make_cctv(id=100, desc='lobby', private_url='rtsp://user:pass@host/1', **extra):
    cctv = {'id': id, 'desc': desc, 'private_url': private_url}
    cctv.update(extra)
    return cctv


class DynamicConfigTestCase(unittest.TestCase):
    """Clears dynamic_config's process-global caches before each test.

    resolve_rtsp_uri() caches resolved credentials in
    _resolved_rtsp_credentials at module scope -- left uncleared, a result
    from one test would leak into and silently affect another.
    """

    def setUp(self):
        dc._resolved_rtsp_credentials.clear()
        dc._last_raw_responses.clear()


class InjectRtspCredentialsTests(DynamicConfigTestCase):
    def test_injects_into_credential_less_url(self):
        result = dc.inject_rtsp_credentials('rtsp://host:554/stream', 'space', 'p@ss!')
        self.assertEqual(result, 'rtsp://space:p%40ss%21@host:554/stream')

    def test_leaves_url_with_existing_credentials_unchanged(self):
        result = dc.inject_rtsp_credentials('rtsp://already:there@host/stream', 'space', 'pass')
        self.assertEqual(result, 'rtsp://already:there@host/stream')

    def test_handles_source_url_with_no_port(self):
        result = dc.inject_rtsp_credentials('rtsp://host/stream', 'u', 'p')
        self.assertEqual(result, 'rtsp://u:p@host/stream')


class ResolveRtspUriTests(DynamicConfigTestCase):
    def test_returns_url_unchanged_when_already_credentialed(self):
        with patch.object(dc, 'cv2') as mock_cv2:
            result = dc.resolve_rtsp_uri('cam1', 'rtsp://u:p@host/1')
        self.assertEqual(result, 'rtsp://u:p@host/1')
        mock_cv2.VideoCapture.assert_not_called()

    def test_resolves_first_working_candidate_and_caches_it(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        with patch.object(dc, 'cv2') as mock_cv2:
            mock_cv2.VideoCapture.return_value = fake_cap
            result = dc.resolve_rtsp_uri(
                'cam1', 'rtsp://host/1', candidates=[('u1', 'p1'), ('u2', 'p2')])
        self.assertEqual(result, 'rtsp://u1:p1@host/1')
        self.assertEqual(dc._resolved_rtsp_credentials['cam1'], ('u1', 'p1'))
        # first candidate already worked -- the second must not be probed
        self.assertEqual(mock_cv2.VideoCapture.call_count, 1)
        fake_cap.release.assert_called_once()

    def test_falls_through_to_second_candidate_when_first_fails(self):
        failing_cap = MagicMock()
        failing_cap.isOpened.return_value = False
        working_cap = MagicMock()
        working_cap.isOpened.return_value = True
        with patch.object(dc, 'cv2') as mock_cv2:
            mock_cv2.VideoCapture.side_effect = [failing_cap, working_cap]
            result = dc.resolve_rtsp_uri(
                'cam1', 'rtsp://host/1', candidates=[('u1', 'p1'), ('u2', 'p2')])
        self.assertEqual(result, 'rtsp://u2:p2@host/1')
        self.assertEqual(dc._resolved_rtsp_credentials['cam1'], ('u2', 'p2'))

    def test_cached_credentials_reused_without_reprobing(self):
        dc._resolved_rtsp_credentials['cam1'] = ('u2', 'p2')
        with patch.object(dc, 'cv2') as mock_cv2:
            result = dc.resolve_rtsp_uri('cam1', 'rtsp://host/1')
        mock_cv2.VideoCapture.assert_not_called()
        self.assertEqual(result, 'rtsp://u2:p2@host/1')

    def test_returns_none_when_every_candidate_fails(self):
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = False
        with patch.object(dc, 'cv2') as mock_cv2:
            mock_cv2.VideoCapture.return_value = fake_cap
            result = dc.resolve_rtsp_uri(
                'cam1', 'rtsp://host/1', candidates=[('u1', 'p1'), ('u2', 'p2')])
        self.assertIsNone(result)
        self.assertEqual(mock_cv2.VideoCapture.call_count, 2)
        self.assertNotIn('cam1', dc._resolved_rtsp_credentials)


class BestEffortKeyTests(unittest.TestCase):
    def test_company_and_desc_known(self):
        key = dc._best_effort_key('acme', make_cctv(id=5, desc='lobby'), make_sensor())
        self.assertEqual(key, 'acme_lobby')

    def test_company_known_cctv_without_desc(self):
        key = dc._best_effort_key('acme', make_cctv(id=5, desc=''), make_sensor())
        self.assertEqual(key, 'acme_5')

    def test_company_unknown_cctv_known(self):
        key = dc._best_effort_key(
            None, make_cctv(id=5, desc='lobby'), make_sensor(vision_node_id=42))
        self.assertEqual(key, 'vn42_lobby')

    def test_company_known_cctv_unknown(self):
        key = dc._best_effort_key('acme', None, make_sensor(device_id='dev9'))
        self.assertEqual(key, 'acme_sensordev9')

    def test_company_and_cctv_both_unknown(self):
        key = dc._best_effort_key(
            None, None, make_sensor(vision_node_id=7, device_id='dev9'))
        self.assertEqual(key, 'vn7_sensordev9')

    def test_falls_back_to_sensor_id_when_device_id_missing(self):
        sensor = {'sensor_id': 55, 'vision_node_id': 7}
        key = dc._best_effort_key(None, None, sensor)
        self.assertEqual(key, 'vn7_sensor55')

    def test_collision_base_key_appends_cctv_id(self):
        key = dc._best_effort_key(
            'acme', make_cctv(id=5, desc='lobby'), make_sensor(),
            collision_base_keys={'acme_lobby'})
        self.assertEqual(key, 'acme_lobby_5')

    def test_non_colliding_base_key_unaffected_by_collision_set(self):
        key = dc._best_effort_key(
            'acme', make_cctv(id=5, desc='lobby'), make_sensor(),
            collision_base_keys={'other_key'})
        self.assertEqual(key, 'acme_lobby')


class FindCollidingBaseKeysTests(unittest.TestCase):
    def make_parsed_group(self, sensors, cctvs, vision_nodes, group_vision_node_ids):
        company_name_by_node = {n['id']: n['name'] for n in vision_nodes}
        cctvs_by_id = {c['id']: c for c in cctvs}
        return (0, 'tok', group_vision_node_ids, sensors, cctvs_by_id, company_name_by_node, group_vision_node_ids)

    def test_no_collision_when_descs_differ(self):
        parsed = [self.make_parsed_group(
            sensors=[make_sensor(vision_node_id=10, cctv_id=100), make_sensor(vision_node_id=10, cctv_id=101)],
            cctvs=[make_cctv(id=100, desc='a'), make_cctv(id=101, desc='b')],
            vision_nodes=[{'id': 10, 'name': 'acme'}],
            group_vision_node_ids=[10],
        )]
        self.assertEqual(dc._find_colliding_base_keys(parsed), set())

    def test_collision_when_two_cctvs_share_company_and_desc(self):
        parsed = [self.make_parsed_group(
            sensors=[make_sensor(vision_node_id=10, cctv_id=157), make_sensor(vision_node_id=10, cctv_id=185)],
            cctvs=[make_cctv(id=157, desc='cym_rnd@abc.com'), make_cctv(id=185, desc='cym_rnd@abc.com')],
            vision_nodes=[{'id': 10, 'name': '정양산업'}],
            group_vision_node_ids=[10],
        )]
        self.assertEqual(dc._find_colliding_base_keys(parsed), {'정양산업_cym_rnd@abc.com'})

    def test_same_desc_in_different_companies_does_not_collide(self):
        parsed = [self.make_parsed_group(
            sensors=[make_sensor(vision_node_id=10, cctv_id=100), make_sensor(vision_node_id=20, cctv_id=200)],
            cctvs=[make_cctv(id=100, desc='lobby'), make_cctv(id=200, desc='lobby')],
            vision_nodes=[{'id': 10, 'name': 'acme'}, {'id': 20, 'name': 'other'}],
            group_vision_node_ids=[10, 20],
        )]
        self.assertEqual(dc._find_colliding_base_keys(parsed), set())


class StatusInfoFieldsTests(unittest.TestCase):
    def test_fields_with_company_name(self):
        fields = dc._status_info_fields(
            make_sensor(device_id='d1', vision_node_id=3), 'acme', 2)
        self.assertEqual(fields, {
            'device_id': 'd1', 'company_name': 'acme',
            'user_group_index': 2, 'vision_node_id': 3,
        })

    def test_company_name_none_becomes_empty_string(self):
        fields = dc._status_info_fields(make_sensor(), None, 0)
        self.assertEqual(fields['company_name'], '')


class BuildCctvEntryTests(DynamicConfigTestCase):
    def test_basic_entry_fields(self):
        sensor = make_sensor(device_id='d1', vision_node_id=10)
        cctv = make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')
        key, entry = dc.build_cctv_entry('acme', sensor, cctv, 'tok123', 0)

        self.assertEqual(key, 'acme_lobby')
        self.assertEqual(entry['id'], 100)
        self.assertEqual(entry['device_id'], 'd1')
        self.assertEqual(entry['company_name'], 'acme')
        self.assertEqual(entry['uri'], 'rtsp://u:p@host/1')
        self.assertEqual(entry['access_token'], 'tok123')
        self.assertIsNone(entry['refresh_token'])
        self.assertEqual(entry['user_group_index'], 0)
        self.assertEqual(entry['vision_node_id'], 10)
        self.assertNotIn('ROI', entry)
        self.assertNotIn('min_obj_size_ratio', entry)
        self.assertNotIn('mqtt_broker_addr', entry)
        self.assertNotIn('mqtt_broker_port', entry)

    def test_key_falls_back_to_cctv_id_when_desc_empty(self):
        sensor = make_sensor()
        cctv = make_cctv(id=100, desc='', private_url='rtsp://u:p@host/1')
        key, _ = dc.build_cctv_entry('acme', sensor, cctv, 'tok', 0)
        self.assertEqual(key, 'acme_100')

    def test_roi_vertices_parsed(self):
        vertices = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]
        cctv = make_cctv(roi_vertices=json.dumps(vertices))
        _, entry = dc.build_cctv_entry('acme', make_sensor(), cctv, 'tok', 0)
        self.assertEqual(entry['ROI'], {
            'img_w': 1, 'img_h': 1,
            'vertices': vertices,
            'vertices_sorted': 1,
        })

    def test_min_obj_size_ratio_set_when_present(self):
        cctv = make_cctv(min_obj_size_ratio='0.05')
        _, entry = dc.build_cctv_entry('acme', make_sensor(), cctv, 'tok', 0)
        self.assertEqual(entry['min_obj_size_ratio'], 0.05)

    def test_mqtt_broker_set_only_when_both_present(self):
        sensor = make_sensor(mqtt_broker_addr='10.0.0.1', mqtt_broker_port=1883)
        _, entry = dc.build_cctv_entry('acme', sensor, make_cctv(), 'tok', 0)
        self.assertEqual(entry['mqtt_broker_addr'], '10.0.0.1')
        self.assertEqual(entry['mqtt_broker_port'], 1883)

    def test_mqtt_broker_omitted_when_only_addr_present(self):
        sensor = make_sensor(mqtt_broker_addr='10.0.0.1')
        _, entry = dc.build_cctv_entry('acme', sensor, make_cctv(), 'tok', 0)
        self.assertNotIn('mqtt_broker_addr', entry)
        self.assertNotIn('mqtt_broker_port', entry)

    def test_returns_none_entry_when_credentials_unresolved(self):
        cctv = make_cctv(private_url='rtsp://host/no-creds')
        with patch.object(dc, 'resolve_rtsp_uri', return_value=None):
            key, entry = dc.build_cctv_entry('acme', make_sensor(), cctv, 'tok', 0)
        self.assertIsNone(entry)
        self.assertEqual(key, 'acme_lobby')

    def test_key_disambiguated_when_base_key_collides(self):
        cctv = make_cctv(id=157, desc='cym_rnd@abc.com', private_url='rtsp://u:p@host/1')
        key, entry = dc.build_cctv_entry(
            '정양산업', make_sensor(), cctv, 'tok', 0,
            collision_base_keys={'정양산업_cym_rnd@abc.com'})
        self.assertEqual(key, '정양산업_cym_rnd@abc.com_157')
        self.assertEqual(entry['id'], 157)

    def test_non_colliding_key_unaffected_by_collision_set(self):
        cctv = make_cctv(id=157, desc='cym_rnd@abc.com', private_url='rtsp://u:p@host/1')
        key, _ = dc.build_cctv_entry(
            '정양산업', make_sensor(), cctv, 'tok', 0,
            collision_base_keys={'unrelated_key'})
        self.assertEqual(key, '정양산업_cym_rnd@abc.com')

    def test_collision_disambiguation_uses_own_resolve_rtsp_uri_cache_key(self):
        # Regression guard for the credential-cache cross-contamination risk:
        # build_cctv_entry() must pass the DISAMBIGUATED key into
        # resolve_rtsp_uri(), not the raw collapsing base key -- otherwise
        # two different cctvs sharing a desc would share a credential-cache
        # entry too.
        cctv = make_cctv(id=157, desc='cym_rnd@abc.com', private_url='rtsp://host/no-creds')
        with patch.object(dc, 'resolve_rtsp_uri', return_value='rtsp://resolved') as mock_resolve:
            dc.build_cctv_entry(
                '정양산업', make_sensor(), cctv, 'tok', 0,
                collision_base_keys={'정양산업_cym_rnd@abc.com'})
        mock_resolve.assert_called_once_with('정양산업_cym_rnd@abc.com_157', 'rtsp://host/no-creds')


class FetchDynamicConfigTests(DynamicConfigTestCase):
    def make_cfg(self, user_groups, test_device_ids=None, excluded_companies=None):
        return SimpleNamespace(user_groups=user_groups, test_device_ids=test_device_ids,
                                excluded_companies=excluded_companies)

    def test_empty_user_groups_returns_none(self):
        result, statuses = dc.fetch_dynamic_config(self.make_cfg([]))
        self.assertIsNone(result)
        self.assertEqual(statuses, {})

    def test_all_groups_fail_to_fetch_returns_none(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 1}])
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = None
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertIsNone(result)
        self.assertEqual(statuses, {})

    def test_sensor_outside_group_vision_node_ids_is_skipped_entirely(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}])
        response = {
            'sensors': [make_sensor(vision_node_id=999, cctv_id=100)],
            'cctvs': [make_cctv(id=100)],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        self.assertEqual(statuses, {})

    def test_successful_sensor_lands_in_result_with_no_failure_status(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}])
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['acme_lobby'])
        self.assertEqual(statuses, {})

    def test_test_device_ids_filters_to_excluded_status(self):
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}], test_device_ids=['keep-me'])
        response = {
            'sensors': [
                make_sensor(sensor_id=1, device_id='keep-me', vision_node_id=10, cctv_id=100),
                make_sensor(sensor_id=2, device_id='skip-me', vision_node_id=10, cctv_id=101),
            ],
            'cctvs': [
                make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1'),
                make_cctv(id=101, desc='b', private_url='rtsp://u:p@host/2'),
            ],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['acme_a'])
        self.assertEqual(statuses['acme_b'][0], dc.STATUS_EXCLUDED_TEST_FILTER)
        self.assertEqual(statuses['acme_b'][1]['device_id'], 'skip-me')

    def test_excluded_companies_filters_to_excluded_status(self):
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}], excluded_companies={'정양산업': []})
        response = {
            'sensors': [
                make_sensor(sensor_id=1, device_id='d1', vision_node_id=10, cctv_id=100),
                make_sensor(sensor_id=2, device_id='d2', vision_node_id=20, cctv_id=101),
            ],
            'cctvs': [
                make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1'),
                make_cctv(id=101, desc='b', private_url='rtsp://u:p@host/2'),
            ],
            'vision_nodes': [
                {'id': 10, 'name': 'acme'},
                {'id': 20, 'name': '정양산업'},
            ],
        }
        cfg.user_groups[0]['vision_node_id'] = [10, 20]
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['acme_a'])
        self.assertEqual(statuses['정양산업_b'][0], dc.STATUS_EXCLUDED_COMPANY)
        self.assertEqual(statuses['정양산업_b'][1]['company_name'], '정양산업')

    def test_excluded_companies_allow_list_permits_named_cctv(self):
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}],
            excluded_companies={'정양산업': [100]})
        response = {
            'sensors': [
                make_sensor(sensor_id=1, device_id='d1', vision_node_id=10, cctv_id=100),
                make_sensor(sensor_id=2, device_id='d2', vision_node_id=10, cctv_id=101),
            ],
            'cctvs': [
                make_cctv(id=100, desc='allowed', private_url='rtsp://u:p@host/1'),
                make_cctv(id=101, desc='not-allowed', private_url='rtsp://u:p@host/2'),
            ],
            'vision_nodes': [{'id': 10, 'name': '정양산업'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['정양산업_allowed'])
        self.assertEqual(statuses['정양산업_not-allowed'][0], dc.STATUS_EXCLUDED_COMPANY)

    def test_excluded_companies_allow_list_matches_by_id_even_when_cctv_unresolved(self):
        # allow_list matching happens on sensor['cctv_id'] directly, so an
        # allow-listed id still passes the exclusion check even when the
        # cctv itself can't be resolved -- it just falls through to
        # unknown_cctv_id instead of excluded_company.
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}],
            excluded_companies={'정양산업': [999]})
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=999)],
            'cctvs': [],
            'vision_nodes': [{'id': 10, 'name': '정양산업'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(statuses['정양산업_sensordev1'][0], dc.STATUS_UNKNOWN_CCTV_ID)

    def test_excluded_companies_empty_allow_list_excludes_everything(self):
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}],
            excluded_companies={'밤서프': []})
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': '밤서프'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        self.assertEqual(statuses['밤서프_lobby'][0], dc.STATUS_EXCLUDED_COMPANY)

    def test_excluded_companies_mixed_empty_and_nonempty_allow_lists(self):
        cfg = self.make_cfg(
            [{'access_token': 't', 'vision_node_id': 10}],
            excluded_companies={'정양산업': [], '밤서프': [101]})
        response = {
            'sensors': [
                make_sensor(sensor_id=1, device_id='d1', vision_node_id=10, cctv_id=100),
                make_sensor(sensor_id=2, device_id='d2', vision_node_id=20, cctv_id=101),
            ],
            'cctvs': [
                make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1'),
                make_cctv(id=101, desc='allowed', private_url='rtsp://u:p@host/2'),
            ],
            'vision_nodes': [
                {'id': 10, 'name': '정양산업'},
                {'id': 20, 'name': '밤서프'},
            ],
        }
        cfg.user_groups[0]['vision_node_id'] = [10, 20]
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['밤서프_allowed'])
        self.assertEqual(statuses['정양산업_a'][0], dc.STATUS_EXCLUDED_COMPANY)

    def test_excluded_companies_empty_does_not_filter(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}], excluded_companies={})
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['acme_lobby'])
        self.assertEqual(statuses, {})

    def test_unknown_cctv_id_status(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}])
        response = {
            'sensors': [make_sensor(device_id='d2', vision_node_id=10, cctv_id=999)],
            'cctvs': [make_cctv(id=100)],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        [(status, fields)] = statuses.values()
        self.assertEqual(status, dc.STATUS_UNKNOWN_CCTV_ID)
        self.assertEqual(fields['company_name'], 'acme')

    def test_no_private_url_status(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}])
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, private_url=None)],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        [(status, _)] = statuses.values()
        self.assertEqual(status, dc.STATUS_NO_PRIVATE_URL)

    def test_vision_node_not_found_status(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': [10, 99]}])
        response = {
            'sensors': [make_sensor(vision_node_id=99, cctv_id=100)],
            'cctvs': [make_cctv(id=100)],
            # vision_node 99 is in this group's id list but absent from the
            # response's own vision_nodes array -- company_name lookup fails
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        [(status, fields)] = statuses.values()
        self.assertEqual(status, dc.STATUS_VISION_NODE_NOT_FOUND)
        self.assertEqual(fields['company_name'], '')

    def test_credential_unresolved_status(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 10}])
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://host/no-creds')],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls, \
             patch.object(dc, 'resolve_rtsp_uri', return_value=None):
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(result, {})
        self.assertEqual(statuses['acme_lobby'][0], dc.STATUS_CREDENTIAL_UNRESOLVED)

    def test_multiple_user_groups_merge_results(self):
        cfg = self.make_cfg([
            {'access_token': 't1', 'vision_node_id': 10},
            {'access_token': 't2', 'vision_node_id': 20},
        ])
        response_a = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'siteA'}],
        }
        response_b = {
            'sensors': [make_sensor(vision_node_id=20, cctv_id=200)],
            'cctvs': [make_cctv(id=200, desc='b', private_url='rtsp://u:p@host/2')],
            'vision_nodes': [{'id': 20, 'name': 'siteB'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.side_effect = [response_a, response_b]
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(set(result.keys()), {'siteA_a', 'siteB_b'})
        self.assertEqual(statuses, {})

    def test_one_group_fetch_failure_does_not_lose_the_others(self):
        cfg = self.make_cfg([
            {'access_token': 't1', 'vision_node_id': 10},
            {'access_token': 't2', 'vision_node_id': 20},
        ])
        response_b = {
            'sensors': [make_sensor(vision_node_id=20, cctv_id=200)],
            'cctvs': [make_cctv(id=200, desc='b', private_url='rtsp://u:p@host/2')],
            'vision_nodes': [{'id': 20, 'name': 'siteB'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.side_effect = [None, response_b]
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['siteB_b'])

    def test_malformed_response_in_one_group_does_not_abort_others(self):
        cfg = self.make_cfg([
            {'access_token': 't1', 'vision_node_id': 10},
            {'access_token': 't2', 'vision_node_id': 20},
        ])
        # Missing 'id' on the cctv entry raises KeyError while building
        # cctvs_by_id -- this group must be skipped, not fatal.
        malformed_response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [{'desc': 'broken', 'private_url': 'rtsp://u:p@host/1'}],
            'vision_nodes': [{'id': 10, 'name': 'siteA'}],
        }
        good_response = {
            'sensors': [make_sensor(vision_node_id=20, cctv_id=200)],
            'cctvs': [make_cctv(id=200, desc='b', private_url='rtsp://u:p@host/2')],
            'vision_nodes': [{'id': 20, 'name': 'siteB'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.side_effect = [malformed_response, good_response]
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(list(result.keys()), ['siteB_b'])

    def test_multi_id_vision_node_group(self):
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': [10, 20]}])
        response = {
            'sensors': [
                make_sensor(sensor_id=1, vision_node_id=10, cctv_id=100),
                make_sensor(sensor_id=2, vision_node_id=20, cctv_id=200),
            ],
            'cctvs': [
                make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1'),
                make_cctv(id=200, desc='b', private_url='rtsp://u:p@host/2'),
            ],
            'vision_nodes': [{'id': 10, 'name': 'siteA'}, {'id': 20, 'name': 'siteB'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(set(result.keys()), {'siteA_a', 'siteB_b'})

    def test_duplicate_desc_within_company_does_not_shadow_either_cctv(self):
        # Regression test for the 157/185 collision: two distinct cctvs under
        # the same company sharing an identical desc must both land in
        # result under disambiguated keys, instead of the second one
        # silently overwriting the first via result[key] = entry.
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 1}])
        response = {
            'sensors': [
                make_sensor(sensor_id=1, device_id='d157', vision_node_id=1, cctv_id=157),
                make_sensor(sensor_id=2, device_id='d185', vision_node_id=1, cctv_id=185),
            ],
            'cctvs': [
                make_cctv(id=157, desc='cym_rnd@abc.com', private_url='rtsp://u:p@host/157'),
                make_cctv(id=185, desc='cym_rnd@abc.com', private_url='rtsp://u:p@host/185'),
            ],
            'vision_nodes': [{'id': 1, 'name': '정양산업'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(set(result.keys()),
                          {'정양산업_cym_rnd@abc.com_157', '정양산업_cym_rnd@abc.com_185'})
        self.assertEqual(result['정양산업_cym_rnd@abc.com_157']['uri'], 'rtsp://u:p@host/157')
        self.assertEqual(result['정양산업_cym_rnd@abc.com_185']['uri'], 'rtsp://u:p@host/185')
        self.assertEqual(statuses, {})

    def test_unique_desc_within_company_is_not_disambiguated(self):
        # Sibling case: only cctvs that actually collide get the id suffix --
        # a unique desc keeps the plain "company_desc" key unchanged.
        cfg = self.make_cfg([{'access_token': 't', 'vision_node_id': 1}])
        response = {
            'sensors': [make_sensor(vision_node_id=1, cctv_id=152)],
            'cctvs': [make_cctv(id=152, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 1, 'name': '정양산업'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertEqual(set(result.keys()), {'정양산업_lobby'})


class GetLastRawResponsesTests(DynamicConfigTestCase):
    def test_empty_before_any_fetch(self):
        self.assertEqual(dc.get_last_raw_responses(), [])

    def test_populated_after_successful_fetch(self):
        cfg = SimpleNamespace(user_groups=[{'access_token': 't', 'vision_node_id': 10}],
                               test_device_ids=None, excluded_companies=None)
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            dc.fetch_dynamic_config(cfg)

        raw = dc.get_last_raw_responses()
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]['user_group_index'], 0)
        self.assertEqual(raw[0]['vision_node_id'], 10)
        self.assertEqual(raw[0]['response'], response)

    def test_still_populated_when_a_group_fails_to_parse(self):
        # Mirrors test_malformed_response_in_one_group_does_not_abort_others:
        # the raw response must survive even though parsing failed downstream.
        cfg = SimpleNamespace(
            user_groups=[{'access_token': 't', 'vision_node_id': 10}],
            test_device_ids=None, excluded_companies=None)
        malformed_response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [{'desc': 'broken', 'private_url': 'rtsp://u:p@host/1'}],
            'vision_nodes': [{'id': 10, 'name': 'siteA'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = malformed_response
            result, statuses = dc.fetch_dynamic_config(cfg)
        self.assertIsNone(result)
        raw = dc.get_last_raw_responses()
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]['response'], malformed_response)

    def test_group_that_fails_to_fetch_is_not_recorded(self):
        cfg = SimpleNamespace(user_groups=[{'access_token': 't', 'vision_node_id': 1}],
                               test_device_ids=None, excluded_companies=None)
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = None
            dc.fetch_dynamic_config(cfg)
        self.assertEqual(dc.get_last_raw_responses(), [])

    def test_fully_failed_cycle_keeps_previous_snapshot(self):
        # A cycle where every group fails to even reach the API (transient
        # outage) should leave the last known-good snapshot in place rather
        # than going blank -- "retry next period", same tolerance
        # fetch_dynamic_config()'s None return documents for its caller.
        cfg = SimpleNamespace(user_groups=[{'access_token': 't', 'vision_node_id': 10}],
                               test_device_ids=None, excluded_companies=None)
        response = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='lobby', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'acme'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = response
            dc.fetch_dynamic_config(cfg)

        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.return_value = None
            dc.fetch_dynamic_config(cfg)

        raw = dc.get_last_raw_responses()
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]['response'], response)

    def test_group_dropped_from_a_later_cycle_is_not_merged_in(self):
        # Within a cycle where at least one OTHER group succeeds, a group
        # that fails to fetch this cycle must not keep showing its stale
        # data from a previous cycle.
        cfg = SimpleNamespace(
            user_groups=[
                {'access_token': 't1', 'vision_node_id': 10},
                {'access_token': 't2', 'vision_node_id': 20},
            ],
            test_device_ids=None, excluded_companies=None)
        response_a = {
            'sensors': [make_sensor(vision_node_id=10, cctv_id=100)],
            'cctvs': [make_cctv(id=100, desc='a', private_url='rtsp://u:p@host/1')],
            'vision_nodes': [{'id': 10, 'name': 'siteA'}],
        }
        response_b = {
            'sensors': [make_sensor(vision_node_id=20, cctv_id=200)],
            'cctvs': [make_cctv(id=200, desc='b', private_url='rtsp://u:p@host/2')],
            'vision_nodes': [{'id': 20, 'name': 'siteB'}],
        }
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.side_effect = [response_a, response_b]
            dc.fetch_dynamic_config(cfg)

        # Next cycle: group A fails to fetch, group B succeeds again.
        with patch.object(dc, 'VisionNodeAPI') as mock_api_cls:
            mock_api_cls.return_value.fetch_sync_data.side_effect = [None, response_b]
            dc.fetch_dynamic_config(cfg)

        raw = dc.get_last_raw_responses()
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0]['vision_node_id'], 20)


class DiffConfigsTests(unittest.TestCase):
    def test_added_and_removed(self):
        old = {'cam1': {'uri': 'a'}}
        new = {'cam2': {'uri': 'b'}}
        added, removed, changed = dc.diff_configs(old, new)
        self.assertEqual(added, {'cam2'})
        self.assertEqual(removed, {'cam1'})
        self.assertEqual(changed, set())

    def test_changed_when_tracked_field_differs(self):
        old = {'cam1': {'uri': 'a', 'min_obj_size_ratio': 0.1}}
        new = {'cam1': {'uri': 'a', 'min_obj_size_ratio': 0.2}}
        _, _, changed = dc.diff_configs(old, new)
        self.assertEqual(changed, {'cam1'})

    def test_unchanged_when_only_untracked_field_differs(self):
        old = {'cam1': {'uri': 'a', 'company_name': 'acme'}}
        new = {'cam1': {'uri': 'a', 'company_name': 'other-corp'}}
        _, _, changed = dc.diff_configs(old, new)
        self.assertEqual(changed, set())

    def test_unrelated_keys_are_neither_added_nor_removed_nor_changed(self):
        old = {'cam1': {'uri': 'a'}}
        new = {'cam1': {'uri': 'a'}}
        added, removed, changed = dc.diff_configs(old, new)
        self.assertEqual((added, removed, changed), (set(), set(), set()))


class RequiresThreadRestartTests(unittest.TestCase):
    def test_true_when_uri_changes(self):
        self.assertTrue(dc.requires_thread_restart({'uri': 'a'}, {'uri': 'b'}))

    def test_true_when_mqtt_broker_addr_changes(self):
        self.assertTrue(dc.requires_thread_restart(
            {'mqtt_broker_addr': 'a'}, {'mqtt_broker_addr': 'b'}))

    def test_true_when_mqtt_broker_port_changes(self):
        self.assertTrue(dc.requires_thread_restart(
            {'mqtt_broker_port': 1883}, {'mqtt_broker_port': 1884}))

    def test_false_when_only_roi_changes(self):
        self.assertFalse(dc.requires_thread_restart(
            {'uri': 'a', 'ROI': {}}, {'uri': 'a', 'ROI': {'x': 1}}))

    def test_false_when_only_min_obj_size_ratio_changes(self):
        self.assertFalse(dc.requires_thread_restart(
            {'uri': 'a', 'min_obj_size_ratio': 0.1}, {'uri': 'a', 'min_obj_size_ratio': 0.2}))


class SaveAndUploadSnapshotTests(DynamicConfigTestCase):
    def make_entry(self, **extra):
        entry = {'snapshot_update_required': True, 'id': 156, 'access_token': 'tok123',
                  'snapshot_url': 'https://api/snap/cam1'}
        entry.update(extra)
        return entry

    def expected_upload_url_endpoint(self, cctv_id=156):
        return f"{dc.VisionNodeAPI.server_url_base}/cctvs/{cctv_id}/snapshot_upload_url"

    def test_skips_entirely_when_flag_not_set(self):
        cam = MagicMock()
        entry = self.make_entry(snapshot_update_required=False)
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post') as mock_post, \
             patch.object(dc.requests, 'put') as mock_put:
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_post.assert_not_called()
        cam.read.assert_not_called()
        mock_cv2.imencode.assert_not_called()
        mock_put.assert_not_called()

    def test_presigned_url_request_failure_skips_upload(self):
        cam = MagicMock()
        entry = self.make_entry()
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', side_effect=requests.exceptions.ConnectionError('boom')), \
             patch.object(dc.requests, 'put') as mock_put:
            dc.save_and_upload_snapshot('cam1', cam, entry)
        cam.read.assert_not_called()
        mock_cv2.imencode.assert_not_called()
        mock_put.assert_not_called()

    def test_presigned_url_missing_from_response_skips_upload(self):
        cam = MagicMock()
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put') as mock_put:
            dc.save_and_upload_snapshot('cam1', cam, entry)
        cam.read.assert_not_called()
        mock_cv2.imencode.assert_not_called()
        mock_put.assert_not_called()

    def test_presigned_url_requested_from_snapshot_upload_url_endpoint(self):
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response) as mock_post, \
             patch.object(dc.requests, 'put') as mock_put:
            mock_cv2.imencode.return_value = (True, MagicMock())
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_post.assert_called_once()
        self.assertEqual(mock_post.call_args.args[0], self.expected_upload_url_endpoint())
        self.assertEqual(mock_post.call_args.kwargs['headers']['Authorization'], 'Bearer tok123')
        fake_post_response.raise_for_status.assert_called_once()
        mock_put.assert_called_once()
        self.assertEqual(mock_put.call_args.args[0], 'https://s3/presigned')

    def test_snapshot_url_field_plays_no_role(self):
        # snapshot_url is absent entirely -- upload still proceeds via the
        # presigned-url flow, which never reads it.
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        del entry['snapshot_url']
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put') as mock_put:
            mock_cv2.imencode.return_value = (True, MagicMock())
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_put.assert_called_once()

    def test_skips_entirely_when_frame_read_fails(self):
        cam = MagicMock()
        cam.read.return_value = None
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put') as mock_put:
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_cv2.imencode.assert_not_called()
        mock_put.assert_not_called()

    def test_skips_upload_when_jpeg_encode_fails(self):
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put') as mock_put:
            mock_cv2.imencode.return_value = (False, None)
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_put.assert_not_called()

    def test_uploads_raw_frame_when_due(self):
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        fake_put_response = MagicMock()
        encoded = MagicMock()
        encoded.tobytes.return_value = b'jpeg-bytes'
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put', return_value=fake_put_response) as mock_put:
            mock_cv2.imencode.return_value = (True, encoded)
            dc.save_and_upload_snapshot('cam1', cam, entry)
        mock_cv2.imencode.assert_called_once_with('.jpg', 'frame')
        mock_put.assert_called_once()
        self.assertEqual(mock_put.call_args.args[0], 'https://s3/presigned')
        self.assertEqual(mock_put.call_args.kwargs['data'], b'jpeg-bytes')
        fake_put_response.raise_for_status.assert_called_once()

    def test_uploads_every_cycle_while_flag_stays_true(self):
        # No edge-triggering: calling twice in a row with the flag still
        # True uploads twice, unlike the old once-per-stretch behavior. Each
        # cycle also re-acquires its own presigned URL, since a presigned
        # URL is single-use/short-lived and must not be cached.
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response) as mock_post, \
             patch.object(dc.requests, 'put') as mock_put:
            mock_cv2.imencode.return_value = (True, MagicMock())
            dc.save_and_upload_snapshot('cam1', cam, entry)
            dc.save_and_upload_snapshot('cam1', cam, entry)
        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(mock_put.call_count, 2)

    def test_upload_failure_does_not_raise(self):
        cam = MagicMock()
        cam.read.return_value = 'frame'
        entry = self.make_entry()
        fake_post_response = MagicMock()
        fake_post_response.json.return_value = {'presigned_url': 'https://s3/presigned'}
        with patch.object(dc, 'cv2') as mock_cv2, \
             patch.object(dc.requests, 'post', return_value=fake_post_response), \
             patch.object(dc.requests, 'put', side_effect=requests.exceptions.ConnectionError('boom')):
            mock_cv2.imencode.return_value = (True, MagicMock())
            dc.save_and_upload_snapshot('cam1', cam, entry)  # must not raise


if __name__ == '__main__':
    unittest.main()
