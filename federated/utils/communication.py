"""Communication cost utils"""

import pickle
from typing import Any


def calculate_communication_cost(data: Any) -> int:
    """Get size in bytes"""
    return len(pickle.dumps(data))


def format_communication_cost(bytes_cost: int) -> str:
    """Format bytes to MB"""
    mb_cost = bytes_cost / (1024 * 1024)
    return f"{mb_cost:.2f} MB"