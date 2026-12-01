"""
Sparse component: UTCG, UUCG, and critic.
"""

from .critic import SparseCritic, UTCG, UUCG
from .layers import SparseMPLayer

__all__ = ["SparseCritic", "SparseMPLayer", "UTCG", "UUCG"]
