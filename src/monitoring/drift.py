"""Population Stability Index (PSI) for simple drift checks."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _safe_log(x: float) -> float: # Safe log function that returns 0 if the input is less than or equal to 0
    if x <= 0:
        return 0.0
    return math.log(x) # Otherwise, return the natural logarithm of the input


def psi(expected: list[float], actual: list[float], bins: int = 10) -> float:
    """
    PSI for two samples using quantile bins from expected(training data).
    expected(training data)/actual(recent data) are 1-D numeric lists (e.g. char lengths).
    """
    if len(expected) < bins or len(actual) < 1: # the length of the expected(training data) list should be greater than the number of bins and the length of the actual(recent data) list should be greater than 0
        return 0.0
    sorted_e = sorted(expected) # sort the expected(training data) list
    edges = [sorted_e[int(i * (len(sorted_e) - 1) / bins)] for i in range(bins + 1)] # create the edges for the bins (Quantile binning)
    # ensure the edges are unique and in increasing or
    edges = sorted(set(edges)) # deduplicate the edges and sort the edges
    if len(edges) < 2: # the number of unique edges should be at least 2, otherwise return 0
        return 0.0

    def pct_in_bins(vals: list[float]) -> list[float]: # function to calculate the percentage of the values in the bins
        counts = [0] * (len(edges) - 1) # initialize the counts list with 0
        for v in vals:
            for i in range(len(edges) - 1): # iterate over the edges
                lo, hi = edges[i], edges[i + 1] # get the lower and upper bounds of the current bin
                if i == len(edges) - 2 and v >= lo and v <= hi: # if the value is greater than or equal to the lower bound and less than or equal to the upper bound
                    counts[i] += 1 # increment the count for the current bin
                    break
                if lo <= v < hi: # if the value is greater than or equal to the lower bound and less than the upper bound
                    counts[i] += 1 # increment the count for the current bin
                    break
        total = sum(counts) or 1 # calculate the total number of values in the bins
        return [c / total for c in counts] # return the percentage of the values in the bins

    e_pct = pct_in_bins(expected) # calculate the percentage of the values in the bins for the expected(training data)
    a_pct = pct_in_bins(actual) # calculate the percentage of the values in the bins for the actual(recent data)
    eps = 1e-6 # set the epsilon to 1e-6
    s = 0.0 # initialize the s to 0.0
    for e, a in zip(e_pct, a_pct): # iterate over the expected and actual percentages
        e2 = max(e, eps) # get the maximum of the expected percentage and the epsilon
        a2 = max(a, eps) # get the maximum of the actual percentage and the epsilon
        s += (a2 - e2) * _safe_log(a2 / e2) # calculate the PSI value
    return float(s)


def psi_categorical(expected_dist: dict[str, float], actual_labels: list[str]) -> float:
    """PSI over label distribution (expected(training data) proportions)."""
    if not actual_labels: # if the actual labels list is empty, return 0
        return 0.0
    n = len(actual_labels) # get the number of actual labels
    act: dict[str, float] = {} # initialize the act dictionary
    for lab in actual_labels: # iterate over the actual labels
        act[lab] = act.get(lab, 0.0) + 1.0 # increment the count for the current label
    for k in act: # iterate over the act dictionary
        act[k] /= n # calculate the percentage of the current label
    keys = set(expected_dist) | set(act) # get the set of keys from the expected and actual distributions
    eps = 1e-6 # set the epsilon to 1e-6
    s = 0.0 # initialize the s to 0.0
    for k in keys: # iterate over the keys
        e = max(float(expected_dist.get(k, eps)), eps) # get the maximum of the expected percentage and the epsilon
        a = max(float(act.get(k, eps)), eps) # get the maximum of the actual percentage and the epsilon
        s += (a - e) * _safe_log(a / e) # calculate the PSI value
    return float(s)


def load_baseline(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f: # open the file and load the JSON data
        return json.load(f)


def max_psi_vs_baseline(
    baseline: dict[str, Any],
    recent_texts: list[str],
    recent_labels: list[str],
) -> float:
    """Combine char-length PSI and label PSI into one scalar (max) to represent the overall drift."""
    from src.features.drift_baseline import char_lengths

# Synthetic reference sample from baseline mean/std.
    mean = float(baseline["text_char_len"]["mean"]) # get the mean of the character lengths
    std = max(float(baseline["text_char_len"]["std"]), 1e-6) # get the standard deviation of the character lengths
    rng_expected = [mean + (i / 100.0 - 0.5) * 6 * std for i in range(500)] # create the synthetic reference sample
    recent_lens = char_lengths(recent_texts).tolist() # get the character lengths of the recent texts
    psi_len = psi(rng_expected, recent_lens, bins=10) # calculate the PSI value for the character lengths
    psi_lab = psi_categorical(baseline.get("label_dist", {}), recent_labels) # calculate the PSI value for the labels
    return max(psi_len, psi_lab) # return the maximum of the PSI values
