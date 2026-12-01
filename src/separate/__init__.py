"""
Separate component: DLBE and ISA.
"""

from .dlbe import DynamicLocalBipartiteEncoder
from .isa import IdentityAwareSharedActor

__all__ = ["DynamicLocalBipartiteEncoder", "IdentityAwareSharedActor"]
