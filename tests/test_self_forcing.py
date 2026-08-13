from rot_extensions import RolloutAlignmentConfig, RolloutAlignmentScheduler


def test_rollout_alignment_scheduler_warms_up_and_ramps():
    scheduler = RolloutAlignmentScheduler(
        RolloutAlignmentConfig(
            warmup_steps=10,
            ramp_steps=10,
            start_weight=0.0,
            end_weight=1.0,
        )
    )

    assert scheduler.weight(0) == 0.0
    assert scheduler.weight(10) == 0.0
    assert 0.0 < scheduler.weight(15) < 1.0
    assert scheduler.weight(20) == 1.0
    assert scheduler.weight(100) == 1.0
