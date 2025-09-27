# Assignment 8 — Efficient CPA (Zero-Value Power Model)
**Student**: *Omidi Zadeh*

This package implements the **progressive/online CPA** required by the assignment: we stream the 1,000,000 traces **once** and maintain all sufficient statistics to compute correlation efficiently at checkpoints and at the end.

> Target: **recover the 2nd key byte** (counting from 1 in the PDF).  
> Power model: **zero-value model** (the event that a specific intermediate equals zero).  
> Architecture: AES round-based; you should see round-aligned correlation peaks in the final plot.

## How to run
```bash
pip install -r requirements.txt

# Example
python -m src.main   --traces_dir "/path/to/Traces_Folder"   --out_dir outputs   --settings configs/settings.json
```
- `--traces_dir` is the directory that contains the **100** files `Traces_1.dat`..`Traces_100.dat`.
- Outputs go to `outputs/`:
  - `key.txt` — recovered **second key byte** in HEX & DEC
  - `description.txt` — how many traces were needed (from checkpoints) & runtime
  - `figs/plot_k_corr.png` — max |corr| per key (final)
  - `figs/plot_nrtraces_corr.png` — max |corr| per key vs #traces (checkpoints)
  - `figs/plot_points_corr.png` — correlation of **all** 256 candidates over 10k points

## Design & Efficiency
- **Streaming reader** (`iter_blocks`) ingests each `.dat` **once**, in blocks (`block_size` in configs).
- **Zero-value trick**: for a given plaintext byte *p*, **exactly one** key guess *k* makes the chosen intermediate zero, so per-trace we only update a **single** key accumulator row instead of 256 — this makes the algorithm scalable.
- **Online sums** (int64 accumulators):
  - `sum_y[t]`, `sum_y2[t]` over all traces (per point)
  - `sum_x[k]` over traces (per key; binary model)
  - `sum_xy[k, t]` only for the *matching* key guess of each trace
- **Correlation** at any time `n`:
  \[
  r_{k,t} = \frac{n\,\Sigma_{xy}[k,t] - \Sigma_x[k]\,\Sigma_y[t]}{\sqrt{(n\,\Sigma_{x^2}[k] - \Sigma_x[k]^2)\,(n\,\Sigma_{y^2}[t] - \Sigma_y[t]^2)}}
  \]
  with binary `x` so `\Sigma_{x^2} = \Sigma_x`. Implemented fully vectorized in NumPy.

## Configs
See `configs/settings.json`:
- `byte_index_1based`: **2** (second byte)
- `schedule_traces`: checkpoints for the over-traces plot (tune as you like)
- `block_size`: I/O batch size (e.g., 512 or 1024)

## Plots (PNG only)
- **plot_k_corr.png**: 256-key curve of max |corr| after all traces.
- **plot_nrtraces_corr.png**: evolution of max |corr| by key over checkpoints.
- **plot_points_corr.png**: for the final `n`, correlation of all 256 candidates across the 10,000 points.

## Compliance
- No trace/plaintext/ciphertext files are included in this package.
- All figures are **PNG** (no vector graphics), single chart per figure, no custom colors.
- Heavy computation uses **NumPy** vectorization; I/O uses block streaming.

## Optional: recover full 16 bytes
This scaffold focuses on the **second** byte (as required). To extend to full key, repeat the same pipeline with `byte_index_1based = 1..16` and verify with a (plaintext, ciphertext) pair using standard AES.


