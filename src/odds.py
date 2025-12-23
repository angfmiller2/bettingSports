"""
Odds conversion utilities for converting between different odds formats.
"""

import numpy as np


def decimal_to_implied_prob(decimal_odds: float) -> float:
    """
    Convert decimal odds to implied probability.
    
    Formula: implied_probability = 1.0 / decimal_odds
    
    Args:
        decimal_odds: Decimal odds (e.g., 2.5 means a 1 unit bet returns 2.5 units)
    
    Returns:
        Implied probability as a float between 0 and 1.
        Returns np.nan if decimal_odds is missing, <= 1, or NaN.
    
    Examples:
        >>> decimal_to_implied_prob(2.0)
        0.5
        >>> decimal_to_implied_prob(1.5)
        0.6666666666666666
    """
    if decimal_odds is None or np.isnan(decimal_odds) or decimal_odds <= 1:
        return np.nan
    return 1.0 / decimal_odds


def american_to_decimal(american_odds: float) -> float:
    """
    Convert American odds to decimal odds.
    
    For positive American odds: decimal = 1 + american_odds / 100
    For negative American odds: decimal = 1 + 100 / abs(american_odds)
    
    Args:
        american_odds: American odds (e.g., +150 means bet 100 to win 150,
                       -200 means bet 200 to win 100)
    
    Returns:
        Decimal odds as a float.
        Returns np.nan if american_odds is invalid, zero, or NaN.
    
    Examples:
        >>> american_to_decimal(150)
        2.5
        >>> american_to_decimal(-200)
        1.5
    """
    if american_odds is None or np.isnan(american_odds) or american_odds == 0:
        return np.nan
    
    if american_odds > 0:
        return 1 + american_odds / 100
    elif american_odds < 0:
        return 1 + 100 / abs(american_odds)
    else:
        return np.nan


def american_to_implied_prob(american_odds: float) -> float:
    """
    Convert American odds to implied probability (with vig).
    
    For positive American odds: prob = 100 / (american_odds + 100)
    For negative American odds: prob = abs(american_odds) / (abs(american_odds) + 100)
    
    Args:
        american_odds: American odds (e.g., +150 means bet 100 to win 150,
                       -200 means bet 200 to win 100)
    
    Returns:
        Implied probability as a float between 0 and 1.
        Returns np.nan if american_odds is invalid, zero, or NaN.
    
    Examples:
        >>> american_to_implied_prob(150)
        0.4
        >>> american_to_implied_prob(-200)
        0.6666666666666666
    """
    if american_odds is None or np.isnan(american_odds) or american_odds == 0:
        return np.nan
    
    if american_odds > 0:
        return 100 / (american_odds + 100)
    elif american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    else:
        return np.nan


def remove_vig_two_way(p_a: float, p_b: float) -> tuple[float, float]:
    """
    Remove vig (bookmaker's margin) from two-way implied probabilities.
    
    Normalizes the probabilities so they sum to 1.0 by dividing each by their sum.
    This removes the overround/vig that bookmakers build into their odds.
    
    Args:
        p_a: Implied probability for outcome A (between 0 and 1, with vig)
        p_b: Implied probability for outcome B (between 0 and 1, with vig)
    
    Returns:
        Tuple of (p_a_no_vig, p_b_no_vig) as floats between 0 and 1 that sum to 1.0.
        Returns (np.nan, np.nan) if either input is NaN, <= 0, or if their sum <= 0.
    
    Examples:
        >>> remove_vig_two_way(0.55, 0.50)
        (0.5238095238095238, 0.47619047619047616)
        >>> remove_vig_two_way(0.5, 0.5)
        (0.5, 0.5)
    """
    if p_a is None or p_b is None or np.isnan(p_a) or np.isnan(p_b) or p_a <= 0 or p_b <= 0:
        return (np.nan, np.nan)
    
    s = p_a + p_b
    if s <= 0:
        return (np.nan, np.nan)
    
    return (p_a / s, p_b / s)


def vig_overround_two_way(p_a: float, p_b: float) -> float:
    """
    Calculate the vig (bookmaker's margin/overround) from two-way implied probabilities.
    
    The vig is the excess probability over 1.0 that bookmakers build into their odds.
    A positive vig indicates the bookmaker's margin (e.g., 0.05 = 5% vig).
    
    Args:
        p_a: Implied probability for outcome A (between 0 and 1, with vig)
        p_b: Implied probability for outcome B (between 0 and 1, with vig)
    
    Returns:
        The vig/overround as a float: (p_a + p_b) - 1
        Returns np.nan if either input is invalid (None, NaN, etc.)
    
    Examples:
        >>> vig_overround_two_way(0.55, 0.50)
        0.05
        >>> vig_overround_two_way(0.5, 0.5)
        0.0
    """
    if p_a is None or p_b is None or np.isnan(p_a) or np.isnan(p_b):
        return np.nan
    
    return (p_a + p_b) - 1

