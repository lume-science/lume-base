"""
Module that creates a variable type for openpmd-beamphysics particle groups.

beamphysics is imported on first use, not at module import, so that importing
`lume.variables` does not load it.
"""

from typing import TYPE_CHECKING, Any

from lume.variables.variable import Variable

if TYPE_CHECKING:
    from beamphysics import ParticleGroup as ParticleGroup


def _particle_group_type() -> type:
    """Import and return the ParticleGroup class."""
    try:
        from beamphysics import ParticleGroup
    except ImportError:
        from pmd_beamphysics import ParticleGroup
    return ParticleGroup


def __getattr__(name: str) -> Any:
    # Keeps `from lume.variables.particle_group import ParticleGroup` working.
    if name == "ParticleGroup":
        return _particle_group_type()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ParticleGroupVariable(Variable):
    def validate_value(self, value: Any):
        """
        Validates the given value.

        Attributes
        ----------
        value: Any
            The value to be validated.

        Raises
        ------
        TypeError:
            If the value is not of type ParticleGroup.
        """
        if not isinstance(value, _particle_group_type()):
            message = f"Value must be of type ParticleGroup, but got {type(value)}."
            raise TypeError(message)
