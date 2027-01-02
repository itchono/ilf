"""Tests for the public package exports and SI container contracts."""

import ilf
from ilf import guidance, sim, studies


def test_top_level_and_sim_export_public_containers():
    assert set(ilf.__all__) >= {
        "ImpulseSequence",
        "Trajectory",
        "TrajectoryMetrics",
        "DiscreteResult",
    }
    for name in ilf.__all__:
        assert getattr(ilf, name) is not None

    assert set(sim.__all__) >= {
        "ContinuousResult",
        "DiscreteResult",
        "ImpulseSequence",
        "Trajectory",
        "TrajectoryMetrics",
        "propagate_continuous_guidance",
        "propagate_discrete_guidance",
        "propagate_discrete_guidance_j2",
        "propagate_discrete_guidance_rendezvous",
        "propagate_discrete_guidance_rendezvous_j2",
    }
    for name in sim.__all__:
        assert getattr(sim, name) is not None


def test_guidance_and_studies_exports():
    assert set(guidance.__all__) >= {
        "CCM",
        "ICCM",
        "IQLaw",
        "Ilgen",
        "ImpIlgen",
        "QLaw",
        "ContinuousGuidance",
        "DiscreteGuidance",
        "est_dv_go",
        "augment_target_naasz",
        "register_guidance_law",
    }
    for name in guidance.__all__:
        assert getattr(guidance, name) is not None

    assert set(studies.__all__) >= {
        "generate_cases",
        "load_cases",
        "run_campaign",
        "resolve_gamma",
        "parse_case_ids",
    }
    for name in studies.__all__:
        assert getattr(studies, name) is not None
