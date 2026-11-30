"""test_lane_keeping.py  --  src/navigation/lane_keeping.py

LaneKeepingNavigator against the Navigation contract checks
(navigation_checks.py), then its own behavior: stop triggers, which offset it
steers by, the steering clamp and the stall-duty floor.

--software  Hand-built packets. No camera or Pi.
"""
import pytest

from src.navigation.lane_keeping import (
    BASE_SPEED, GAIN_SCALE, KP_CM, KP_HEADING, NORM_TO_CM, MAX_STEERING_ADJ,
    LaneKeepingNavigator,
)
from src.navigation.navigation_contract import BRAKE, STALL_DUTY, Command, Navigator, command_problems
from src.tests.navigation_checks import (
    check_commands, check_stale_lane_slows_then_stops,
    check_steers_toward_center, frames, packet,
)


def nav(**kw):
    return LaneKeepingNavigator(**kw)


@pytest.mark.software
def test_the_gains_the_robot_drives_with():
    # BASE_SPEED from the bench demo (2026-09-30); the cm gains ported per true cm from the
    # normalized steering every run used until 2026-11-12 (lane_keeping.py says how); the cap
    # 2026-11-30, so full steering never stops the inner wheel
    assert BASE_SPEED == 0.40 and MAX_STEERING_ADJ == 0.38
    assert (KP_CM, GAIN_SCALE, KP_HEADING) == (0.025, 0.12, 0.010)
    assert NORM_TO_CM == 8.52                                      # half the lane ROI x config.CM_PER_PX


@pytest.mark.software
@pytest.mark.parametrize("cm", [0.5, 2.0, 4.0, 6.0])
def test_the_cm_gains_steer_as_the_robot_did_until_2026_11_12_at_the_same_true_offset(cm):
    # Then: offset x 0.30 x (1 + 0.05 x |offset| x 30), a unit being 216 px x 0.035515 cm/px,
    # on an offset that read 0.63 of the true cm (P3's slope, 3 Nov). Now the offset reads it whole
    unit_cm = 216 * 0.035515
    then_read = 0.63 * cm
    then = (then_read / unit_cm) * 0.30 * (1 + 0.05 * (then_read / unit_cm) * 30)
    n = nav(max_steering_adj=1.0)
    n.update(packet(lane_offset=0.0, lane_offset_cm=cm))
    assert n.record["steer"] == pytest.approx(then, rel=0.03)     # before the stall-duty lift of a slow wheel


@pytest.mark.software
def test_full_steering_needs_an_offset_past_the_lane_line():
    # Half the 14 cm lane is 7 cm: inside it, steering stays below the cap
    n = nav()
    n.update(packet(lane_offset_cm=7.0))
    assert abs(n.record["steer"]) < MAX_STEERING_ADJ


@pytest.mark.software
def test_it_is_a_navigator():
    assert isinstance(nav(), Navigator)


@pytest.mark.software
def test_every_command_is_valid():
    mixed = frames([{"lane_status": s, "lane_offset": o, "drive_state": d, "heading_error": h}
                    for s in ("vision", "hold", "stale") for o in (-1.0, -0.2, 0.0, 0.2, 1.0)
                    for d in ("go", "caution", "stop") for h in (-90.0, 0.0, 90.0)])
    assert check_commands(nav(), mixed) == []


@pytest.mark.software
def test_steers_toward_center_both_ways():
    assert check_steers_toward_center(nav()) == []


@pytest.mark.software
def test_alone_it_keeps_full_speed_on_a_stale_lane():
    # Slowing and ending the run on a stale lane is the end-of-course rule's job
    # (navigation.Navigation); lane keeping on its own just steers by heading
    assert check_stale_lane_slows_then_stops(nav())


@pytest.mark.software
@pytest.mark.parametrize("fields", [{"drive_state": "stop"}, {"drive_state": "caution"}, {"stop_sign_detected": True},
                                    {"stop_line_detected": True, "stop_line_distance_px": 2.0,
                                     "stop_line_distance_cm": 0.0}])
def test_lane_keeping_never_stops_for_signs_lights_or_lines(fields):
    # navigation.Navigation's rules decide stops; lane keeping only steers
    assert nav().update(packet(**fields)) == Command(BASE_SPEED, BASE_SPEED)


@pytest.mark.software
def test_centered_drives_straight_at_the_base_speed():
    assert nav().update(packet()) == Command(BASE_SPEED, BASE_SPEED)


@pytest.mark.software
def test_on_vision_it_steers_by_cm_when_there_is_a_scale():
    cmd = nav().update(packet(lane_offset=0.9, lane_offset_cm=2.0))
    steer = 2.0 * KP_CM * (1.0 + GAIN_SCALE * 2.0)
    assert cmd.left == pytest.approx(BASE_SPEED - steer)
    assert cmd.right == pytest.approx(BASE_SPEED + steer)


@pytest.mark.software
def test_on_vision_without_a_scale_it_steers_by_the_normalized_offset_converted_to_cm():
    cmd = nav().update(packet(lane_offset=-0.2))
    cm = -0.2 * NORM_TO_CM
    steer = cm * KP_CM * (1.0 + GAIN_SCALE * abs(cm))
    assert cmd.left == pytest.approx(BASE_SPEED - steer)
    assert cmd.right == pytest.approx(BASE_SPEED + steer)


@pytest.mark.software
@pytest.mark.parametrize("status", ["hold", "stale"])
def test_without_vision_it_steers_against_the_heading_turned(status):
    # heading + = turned right, so it steers left: left slower
    cmd = nav().update(packet(lane_status=status, lane_offset=0.9, heading_error=5.0))
    assert cmd.left == pytest.approx(BASE_SPEED - 5.0 * KP_HEADING)
    assert cmd.right == pytest.approx(BASE_SPEED + 5.0 * KP_HEADING)


@pytest.mark.software
def test_an_unknown_lane_status_drives_straight():
    assert nav().update(packet(lane_status="unknown", lane_offset=1.0)) == Command(BASE_SPEED, BASE_SPEED)


@pytest.mark.software
def test_full_steering_is_clamped_and_keeps_the_inner_wheel_rolling():
    cmd = nav().update(packet(lane_offset=1.0, lane_offset_cm=100.0))
    assert cmd.right == pytest.approx(BASE_SPEED + MAX_STEERING_ADJ)
    assert cmd.left == STALL_DUTY                   # 0.40 - 0.38, lifted: no pivot on the inner wheel
    assert command_problems(cmd) == []


@pytest.mark.software
def test_a_slow_inner_wheel_is_lifted_to_the_stall_duty():
    cmd = nav(max_steering_adj=0.30).update(packet(lane_offset=1.0, lane_offset_cm=100.0))
    assert cmd.left == STALL_DUTY                   # 0.40 - 0.30 = 0.10 would stall
    assert command_problems(cmd) == []


@pytest.mark.software
def test_a_duty_that_would_reverse_is_lifted_to_the_reverse_stall_duty():
    cmd = nav(base_speed=0.25, max_steering_adj=0.40).update(packet(lane_offset=1.0, lane_offset_cm=100.0))
    assert cmd.left == -STALL_DUTY and cmd.right == pytest.approx(0.65)


@pytest.mark.software
@pytest.mark.parametrize("duty, out", [(0.0, 0.0), (5e-5, 0.0), (0.1, STALL_DUTY), (-0.1, -STALL_DUTY),
                                       (1.5, 1.0), (-1.5, -1.0), (0.5, 0.5)])
def test_sanitize_duty(duty, out):
    assert nav()._sanitize_duty(duty) == out


@pytest.mark.software
def test_base_speed_is_clamped_to_the_stall_duty_and_one():
    assert nav(base_speed=0.1).base_speed == STALL_DUTY and nav(base_speed=2.0).base_speed == 1.0


@pytest.mark.software
def test_reset_changes_nothing():
    n = nav()
    before = n.update(packet(lane_offset=0.3))
    n.reset()
    assert n.update(packet(lane_offset=0.3)) == before


@pytest.mark.software
def test_a_command_the_contract_rejects_becomes_a_brake(monkeypatch):
    # The last safety net: _sanitize_duty keeps every duty valid today, so break it on purpose
    n = nav()
    monkeypatch.setattr(n, "_sanitize_duty", lambda duty: 0.1)
    assert n.update(packet()) == BRAKE


@pytest.mark.software
@pytest.mark.parametrize("field, small, large", [("lane_offset_cm", 1.0, 4.0), ("lane_offset", 0.05, 0.2)])
def test_the_steering_gain_grows_with_the_offset_the_same_way_both_sides(field, small, large):
    def steer(offset):
        cmd = nav(max_steering_adj=1.0).update(packet(**{field: offset}))
        return (cmd.right - cmd.left) / 2.0
    assert steer(large) / large > steer(small) / small > 0      # bigger offset, bigger gain
    assert steer(-large) == pytest.approx(-steer(large))         # symmetric


@pytest.mark.software
def test_zero_gain_scale_is_plain_proportional_steering():
    cmd = nav(gain_scale=0.0).update(packet(lane_offset_cm=3.0))
    assert cmd.left == pytest.approx(BASE_SPEED - 3.0 * KP_CM)


@pytest.mark.software
@pytest.mark.parametrize("fields, source", [
    ({"lane_offset_cm": 2.0}, "offset_cm"), ({"lane_offset": 0.2}, "offset"),
    ({"lane_status": "hold", "heading_error": 5.0}, "heading"),
    ({"lane_status": "stale", "heading_error": 5.0}, "heading"), ({"lane_status": "unknown"}, "none"),
])
def test_record_names_what_the_steering_came_from_and_its_value(fields, source):
    n = nav()
    cmd = n.update(packet(**fields))
    assert n.record["reason"] == "steer" and n.record["source"] == source
    assert n.record["steer"] == pytest.approx((cmd.right - cmd.left) / 2.0)


@pytest.mark.software
def test_record_says_rejected_and_reset_clears_it(monkeypatch):
    n = nav()
    monkeypatch.setattr(n, "_sanitize_duty", lambda duty: 0.1)
    n.update(packet())
    assert n.record["reason"] == "rejected"
    n.reset()
    assert n.record == {}


@pytest.mark.software
def test_steer_splits_clamps_and_records_like_update():
    n = nav()
    assert n.steer(0.05, "heading_hold") == Command(BASE_SPEED - 0.05, BASE_SPEED + 0.05)
    assert n.record == {"reason": "steer", "source": "heading_hold", "steer": 0.05}
    assert n.steer(5.0).right == pytest.approx(BASE_SPEED + MAX_STEERING_ADJ)
    assert n.record["steer"] == MAX_STEERING_ADJ and n.record["source"] == "none"
    assert n.steer(-5.0).left == pytest.approx(BASE_SPEED + MAX_STEERING_ADJ)


@pytest.mark.software
def test_update_steers_through_steer(monkeypatch):
    n, seen = nav(), []
    monkeypatch.setattr(n, "steer", lambda adj, source="none": seen.append((adj, source)) or BRAKE)
    assert n.update(packet(lane_offset=0.2)) == BRAKE and seen[0][1] == "offset" and seen[0][0] > 0
