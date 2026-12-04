"""Tests for evaluation metrics and the deterministic ReplayHarness."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from homeguard.core.config import CameraConfig, Neighbor
from homeguard.core.schemas import Event, EventType, Incident
from homeguard.eval import (
    GroundTruthInterval,
    ReplayHarness,
    compute_roc_auc,
    evaluate_events,
    evaluate_incidents,
    false_alarms_per_camera_per_day,
    load_ground_truth,
)
from homeguard.simulator import build_benign_traffic_scenario, build_burglary_scenario

T0 = datetime(2026, 6, 1, 23, 0, 0, tzinfo=UTC)


def _cams(n: int) -> list[CameraConfig]:
    cams = []
    for i in range(n):
        neighbors = [Neighbor(id=f"cam_{i + 1:02d}", transit_seconds=10)] if i + 1 < n else []
        cams.append(CameraConfig(id=f"cam_{i:02d}", source="0", neighbors=neighbors))
    return cams


class TestMetrics:
    def test_roc_auc_perfect_and_inverted(self) -> None:
        assert compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
        assert compute_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
        assert compute_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5

    def test_roc_auc_validation(self) -> None:
        with pytest.raises(ValueError):
            compute_roc_auc([], [])
        with pytest.raises(ValueError):
            compute_roc_auc([0, 0], [0.1, 0.2])

    def test_false_alarms_per_camera_per_day(self) -> None:
        # 2 false alarms across 4 cameras over 12 hours (0.5 days) = 1.0 FA/cam/day
        rate = false_alarms_per_camera_per_day(
            false_alarm_count=2,
            num_cameras=4,
            duration_seconds=12 * 3600,
        )
        assert rate == pytest.approx(1.0)

    def test_evaluate_events_delay_and_false_positives(self) -> None:
        gt = [
            GroundTruthInterval(
                start=T0,
                end=T0 + timedelta(seconds=20),
                camera_id="cam_00",
            )
        ]
        preds = [
            Event(
                camera_id="cam_00",
                event_type=EventType.PERSON_DETECTED,
                score=0.9,
                timestamp=T0 + timedelta(seconds=1),
            ),
            Event(
                camera_id="cam_00",
                event_type=EventType.LOITERING,
                score=0.7,
                timestamp=T0 + timedelta(seconds=5),
            ),
            Event(
                camera_id="cam_01",
                event_type=EventType.WALL_CLIMB,
                score=0.8,
                timestamp=T0 + timedelta(seconds=60),
            ),
        ]
        res = evaluate_events(preds, gt, num_cameras=2, duration_seconds=86400.0)
        assert res.detection_rate == 1.0
        assert res.mean_delay_seconds == 5.0
        assert res.max_delay_seconds == 5.0
        assert res.true_positives == 1
        assert res.false_positives == 1
        assert res.false_alarms_per_camera_per_day == pytest.approx(0.5)

    def test_evaluate_incidents(self) -> None:
        gt = [GroundTruthInterval(start=T0, end=T0 + timedelta(seconds=30), camera_id="cam_00")]
        inc = Incident(camera_ids=["cam_00", "cam_01"], started_at=T0 + timedelta(seconds=2))
        assert evaluate_incidents([inc], gt) == 1.0


class TestReplayHarness:
    @pytest.mark.parametrize("num_cameras", [1, 2, 4, 8])
    async def test_burglary_replay_scales_across_n_cameras(self, num_cameras: int) -> None:
        cams = _cams(num_cameras)
        scenario = build_burglary_scenario(cams)
        gt_events = [
            GroundTruthInterval(
                start=T0,
                end=T0 + timedelta(seconds=30),
                camera_id=None,
            )
        ]
        gt_incidents = [GroundTruthInterval(start=T0, end=T0 + timedelta(seconds=30))]

        report = await ReplayHarness().run(
            scenario=scenario,
            camera_configs=cams,
            ground_truth_events=gt_events,
            ground_truth_incidents=gt_incidents,
            start_time=T0,
        )
        assert report.num_cameras == num_cameras
        assert report.event_metrics.detection_rate == 1.0
        assert report.event_metrics.false_alarms_per_camera_per_day == 0.0
        assert report.incident_recall == 1.0

    async def test_soak_benign_traffic_zero_false_alarms(self) -> None:
        cams = _cams(4)
        scenario = build_benign_traffic_scenario(cams)
        report = await ReplayHarness().run(
            scenario=scenario,
            camera_configs=cams,
            ground_truth_events=[],
            start_time=T0,
            duration_seconds=86400.0,
        )
        assert report.event_metrics.false_alarms_per_camera_per_day == 0.0
        assert report.incidents == []


class TestAnnotationLoader:
    def test_load_ground_truth_yaml_and_json(self, tmp_path: Path) -> None:
        payload = {
            "events": [
                {
                    "start": "2026-12-10T23:05:00Z",
                    "end": "2026-12-10T23:05:25Z",
                    "camera_id": "cam_00",
                    "label": "loitering",
                }
            ],
            "incidents": [
                {
                    "start": "2026-12-10T23:05:00Z",
                    "end": "2026-12-10T23:06:10Z",
                    "label": "staged_burglary",
                }
            ],
        }
        yaml_file = tmp_path / "ann.yaml"
        yaml_file.write_text(yaml.safe_dump(payload))
        json_file = tmp_path / "ann.json"
        json_file.write_text(json.dumps(payload))

        for path in (yaml_file, json_file):
            ev_gt, inc_gt = load_ground_truth(path)
            assert len(ev_gt) == 1
            assert ev_gt[0].camera_id == "cam_00"
            assert ev_gt[0].start.tzinfo is not None
            assert len(inc_gt) == 1
            assert inc_gt[0].label == "staged_burglary"

    def test_rejects_naive_or_reversed_timestamps(self, tmp_path: Path) -> None:
        bad_naive = tmp_path / "naive.yaml"
        bad_naive.write_text(
            yaml.safe_dump(
                {"events": [{"start": "2026-12-10T23:05:00", "end": "2026-12-10T23:05:10"}]}
            )
        )
        with pytest.raises(ValidationError):
            load_ground_truth(bad_naive)

        bad_order = tmp_path / "order.yaml"
        bad_order.write_text(
            yaml.safe_dump(
                {"events": [{"start": "2026-12-10T23:05:20Z", "end": "2026-12-10T23:05:10Z"}]}
            )
        )
        with pytest.raises(ValidationError):
            load_ground_truth(bad_order)
