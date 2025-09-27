# -*- coding: utf-8 -*-
"""Progressive/online CPA for zero-value power model on a single AES byte.
We stream traces once and update correlation statistics in-place.
"""
import numpy as np
from .aes_tables import SBOX, INV_SBOX

def zero_model_key_for_plain(plain_byte: np.ndarray) -> np.ndarray:
    """For each plaintext byte p, return the *unique* key candidate k such that
    SBOX[p ^ k] == 0. Because SBOX is a permutation, there is exactly one.
    This is k = p ^ INV_SBOX[0].
    """
    inv0 = INV_SBOX[0]
    return np.bitwise_xor(plain_byte, inv0).astype(np.uint8)

def update_sums_block(traces_i1: np.ndarray, pt_u1: np.ndarray, sums):
    """Update running sums with a block of traces (int8), plaintext (uint8).
    'sums' is a dict holding int64 accumulators:
      - 'n'        : int total traces processed so far
      - 'sum_y'    : (P,) int64
      - 'sum_y2'   : (P,) int64
      - 'sum_xy'   : (256,P) int64
      - 'sum_x'    : (256,) int64
    """
    # Cast to int64 for safe accumulation
    Y = traces_i1.astype(np.int64)                    # (B,P)
    sums['sum_y']  += Y.sum(axis=0)                   # (P,)
    sums['sum_y2'] += (Y * Y).sum(axis=0)             # (P,)

    # Identify the unique key id for each row (trace) under zero-model
    k_ids = zero_model_key_for_plain(pt_u1[:, sums['byte_index']])  # (B,)
    # Aggregate by key id: for each k, add sum of traces of rows with that k
    # We avoid Python loops over traces; loop over keys (<=256) is acceptable.
    # Compute counts per key and summed traces per key using grouping.
    # Sort by k to use reduceat
    order = np.argsort(k_ids, kind='stable')
    k_sorted = k_ids[order]
    Y_sorted = Y[order, :]
    # locate segment boundaries
    seg_starts = np.nonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])[0]
    seg_ends   = np.r_[seg_starts[1:], k_sorted.size]

    for s, e in zip(seg_starts, seg_ends):
        k = int(k_sorted[s])
        block_sum = Y_sorted[s:e, :].sum(axis=0)
        sums['sum_xy'][k, :] += block_sum
        sums['sum_x'][k]     += (e - s)

    sums['n'] += Y.shape[0]

def corr_from_sums(sums, upto_n=None):
    """Compute correlation for all 256 key candidates over all points.
    If upto_n is provided (< sums['n']), use a *scaled* view assuming
    that sums correspond to exactly upto_n traces uniformly. This is
    only exact when we snapshot at that n; in this project we compute
    corr at specified checkpoints by calling this function right after reaching them.
    Returns array (256,P) of float64.
    """
    n = sums['n'] if upto_n is None else int(upto_n)
    sum_y  = sums['sum_y'].astype(np.float64)
    sum_y2 = sums['sum_y2'].astype(np.float64)
    sum_xy = sums['sum_xy'].astype(np.float64)
    sum_x  = sums['sum_x'].astype(np.float64)

    # Denominator components (broadcasted)
    # For y:
    den_y = n * sum_y2 - sum_y * sum_y             # shape (P,)
    den_y = np.maximum(den_y, 1e-12)               # avoid /0
    den_y = np.sqrt(den_y)                         # shape (P,)

    # For x (binary model):
    den_x = n * sum_x - sum_x * sum_x              # shape (256,)
    den_x = np.maximum(den_x, 1e-12)
    den_x = np.sqrt(den_x)                         # shape (256,)

    # Numerator for each (k, point)
    # num[k, t] = n*sum_xy[k,t] - sum_x[k]*sum_y[t]
    num = n * sum_xy - sum_x[:, None] * sum_y[None, :]

    # Correlation with broadcasting
    corr = num / (den_x[:, None] * den_y[None, :])
    return corr

def key_from_corr(corr_256xP: np.ndarray):
    """Return (best_key, max_abs_corr_per_key, max_idx_per_key)."""
    abs_corr = np.abs(corr_256xP)
    max_per_key = abs_corr.max(axis=1)              # (256,)
    argmax_idx  = abs_corr.argmax(axis=1)           # (256,)
    best_key = int(max_per_key.argmax())
    return best_key, max_per_key, argmax_idx
