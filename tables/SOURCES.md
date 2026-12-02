# Cells not rebuilt from the released summaries

`check.py` reports these as "not rebuilt": no summary file in `results/` holds them yet.
They will be added with the data record before submission.

| Table | Cell | Status |
|---|---|---|
| RQ3 fix attribution | "C0 chose its token by <1 logit" (63% / 64% / 67%) | computed from the per-token fix-attribution records, not stored in `fixattr_summary.json` |
| RQ4 training-free arms | Tokens changed by the static member constraint (93) | the static arm does not record changed tokens in `test_arms_v2.json` (`changed` is 0) |
| RQ4 probe-triggered context | Every-target fixes / breaks (130 / 129, 196 / 141) | the nets (+1, +55) match `net_all` in `trigger_v2.json`; the fix and break counts are not stored there |
