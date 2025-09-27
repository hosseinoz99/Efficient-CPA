# -*- coding: utf-8 -*-
"""Binary .dat reader for Assignment 8.
File layout:
not | nop | (nop | trace | plaintext | ciphertext)*  (10,000 traces per file)
- not: uint32 little-endian: number of traces (== 10000)
- nop: uint32 little-endian: number of points per trace (== 10000)
- trace: nop bytes, int8 signed
- plaintext: 16 bytes, uint8
- ciphertext: 16 bytes, uint8
"""
import numpy as np

DT_U4_LE = np.dtype('<u4')
DT_I1    = np.dtype('i1')
DT_U1    = np.dtype('u1')

def iter_blocks(path, block_size=512, points_per_trace=10000):
    """Yield blocks of traces for efficiency.
    Returns (trace_block, pt_block, ct_block, n) where shapes:
      - trace_block: (n, points_per_trace) int8
      - pt_block   : (n, 16) uint8
      - ct_block   : (n, 16) uint8
      - n          : int actual number of traces in this block
    """
    with open(path, 'rb') as f:
        header = f.read(8)
        if len(header) < 8:
            raise ValueError("Missing header")
        notr = np.frombuffer(header[:4], dtype=DT_U4_LE)[0]
        nop  = np.frombuffer(header[4:8], dtype=DT_U4_LE)[0]
        if nop != points_per_trace:
            # proceed; but this code assumes fixed length for vectorization
            pass

        read_so_far = 0
        while read_so_far < notr:
            take = int(min(block_size, notr - read_so_far))
            traces = np.empty((take, nop), dtype=DT_I1)
            pts    = np.empty((take, 16), dtype=DT_U1)
            cts    = np.empty((take, 16), dtype=DT_U1)
            for i in range(take):
                nop_i_b = f.read(4)
                if len(nop_i_b) < 4:
                    raise ValueError("Unexpected EOF (nop_i)")
                nop_i = np.frombuffer(nop_i_b, dtype=DT_U4_LE)[0]
                tr_b  = f.read(nop_i)
                if len(tr_b) < nop_i:
                    raise ValueError("Unexpected EOF (trace)")
                traces[i, :] = np.frombuffer(tr_b, dtype=DT_I1)

                pt_b = f.read(16); ct_b = f.read(16)
                if len(pt_b) < 16 or len(ct_b) < 16:
                    raise ValueError("Unexpected EOF (pt/ct)")
                pts[i, :] = np.frombuffer(pt_b, dtype=DT_U1)
                cts[i, :] = np.frombuffer(ct_b, dtype=DT_U1)
            read_so_far += take
            yield traces, pts, cts, take
