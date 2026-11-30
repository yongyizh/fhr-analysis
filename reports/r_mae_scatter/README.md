# R–MAE scatter from saved batch tables

- `r_mae_scatter.pdf`: vector figure (embedded TrueType fonts).
- `r_mae_scatter.png`: 300-dpi rendering.
- `joined_metrics.csv`: one complete pipeline–recording pair per row.
- `plot_r_mae.py`: standalone Python script (NumPy and Matplotlib).
- `validation.json`: join audit and SHA-256 hashes of input tables.
- `caption.txt`: self-contained figure caption.
- `input_*_table.txt`: frozen source tables; no raw signals or pipeline reruns used.
- `descriptive_summary.json`: ranges and illustrative points, derived only from tables.

From the repository root, reproduce the frozen inputs with:

```sh
poetry run python reports/r_mae_scatter/plot_r_mae.py \
  --r reports/r_mae_scatter/input_correlation_table.txt \
  --mae reports/r_mae_scatter/input_mae_table.txt
```

The current data contain 117 complete pairs (9 pipelines × 13 recordings), with
no missing, duplicate, or unmatched entries. Reference and per-recording windows
match. All numeric values retain the two-decimal precision of the input tables.

Many results lie below 10 BPM MAE, but large-error outcomes occur in both DSP
configuration groups. The largest error is fixed non-aware demodulation on
PT19_1 (R 0.24, MAE 70.34 BPM). Specialized non-aware demodulation on PT23 also
has a large error (R 0.29, MAE 52.13 BPM). Thus specialization does not uniformly
improve the result. Among the ML points, the lowest MAE is FUNet v74 on PT17
(R 0.84, MAE 2.29 BPM). Conversely TSLNet v9 on PT13_2 has MAE 5.20 BPM but
R 0.14: small absolute error does not imply strong tracking of HR variation.
The table alone cannot diagnose the physiological or signal-processing cause.

A useful companion would be a patient-level MAE ECDF, one curve per pipeline
with each of the 13 recordings weighted equally. It would show the fraction
of recordings below each MAE threshold, rather than only the scatter geometry.
Do not pool R and MAE into a single score or treat the 117 points as independent.
