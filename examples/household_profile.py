"""Measured G2 household profile; accepts PlannerConfig or CudaSeedConfig.

The profile permits reverse motion and trades some preference for uninterrupted
forward travel for shorter routes. Validate a different robot/load separately.
"""


def configure_household(config):
    config.allow_reverse = True
    config.allow_in_place_rotation = True
    config.minimum_turning_radius = .4
    config.enable_guided_sampling = True
    config.guide_resolution = .2
    config.guide_time_budget_seconds = .02
    config.guided_seed_fraction = .5
    config.global_seed_fraction = .3
    config.guide_corridor_width = .6
    config.quality_time_budget_seconds = .03
    config.in_place_rotation_penalty = .6
    config.non_straight_penalty = .1
    config.reverse_penalty = .25
    config.direction_switch_penalty = .2
    config.steering_change_penalty = .05
    config.max_planning_time_seconds = 2.
    if hasattr(config, "max_expanded_nodes"):
        config.max_expanded_nodes = 2_000_000
    else:
        config.max_evaluated_samples = 2_000_000
    return config
