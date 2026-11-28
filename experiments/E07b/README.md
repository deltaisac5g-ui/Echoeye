# E07b — St Andrews / MathWorks external validation (Tier 2)

**Status:** MEASURED · **PRE-GATE** · image-derived features from the authors' published
spectrograms (their raw-processing chain was read, never executed).

## Headline (RF, four-class)
- Official trial-disjoint split: **0.844**
  (0.672–0.981) · ECE 0.070
- Grouped re-split: **0.684**
  (0.528–0.898) · ECE 0.131

## Reproduce
```bash
python tools/run_e07b_st_andrews.py --config experiments/E07b/config.yaml --stage features
python tools/run_e07b_st_andrews.py --config experiments/E07b/config.yaml --stage train
python -m pytest tests/test_s9_st_andrews.py -q
```

## Domain gap
24/94/207 GHz active monostatic FMCW ≠ 3.75 GHz passive bistatic 5G-NR — never claim
equivalence. Data: CC BY 4.0 (Zenodo 18553708), cite the associated project.
