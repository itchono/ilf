from dataclasses import dataclass

from jax.tree_util import register_dataclass

from .ccm import CCMDef
from .framework import ContinuousGuidance, DiscreteGuidance
from .ilgen import IlgenDef
from .qlaw import QLawDef


def register_guidance_law(cls):
    cls = dataclass(cls)
    # pull out the data fields and meta fields from the dataclass
    meta_fields = ["_is_dimensional"]

    data_fields = [
        f.name
        for f in cls.__dataclass_fields__.values()
        if f.init and f.name not in meta_fields
    ]

    return register_dataclass(cls, data_fields=data_fields, meta_fields=meta_fields)


@register_guidance_law
class CCM(CCMDef, ContinuousGuidance):
    """
    CCM guidance law based on Cartesian state.

    Params
    ------
    k: float
    kp: float
    wp: float
    rp_min: float

    """


@register_guidance_law
class ICCM(CCMDef, DiscreteGuidance):
    """
    Impulsive CCM guidance law based on Cartesian state.

    Params
    ------
    k: float
    kp: float
    wp: float
    rp_min: float

    """


@register_guidance_law
class Ilgen(IlgenDef, ContinuousGuidance):
    """
    Ilgen guidance law based on modified equinoctial elements.

    Params
    ------
    W: 5x5 SPD matrix
    kp: float
    wp: float
    rp_min: float

    """


@register_guidance_law
class ImpIlgen(IlgenDef, DiscreteGuidance):
    """
    Impulsive Ilgen guidance law based on modified equinoctial elements.

    Params
    ------
    W: 5x5 SPD matrix
    kp: float
    wp: float
    rp_min: float

    """


@register_guidance_law
class QLaw(QLawDef, ContinuousGuidance):
    """
    Q-law guidance law based on modified equinoctial elements.

    Params
    ------
    woe: 5-vector
    wp: float
    rp_min: float
    kp: float
    deadband: 5-vector

    """


@register_guidance_law
class IQLaw(QLawDef, DiscreteGuidance):
    """
    Impulsive Q-law guidance law based on modified equinoctial elements.

    Params
    ------
    woe: 5-vector
    wp: float
    rp_min: float
    kp: float
    deadband: 5-vector

    """
