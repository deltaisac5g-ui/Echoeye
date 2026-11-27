# E06 Phase 2 — Limitations (SYNTHETIC)

- **Model:** point scatterers at the blade tip(s); one tip scatterer per blade by default.
  Blade flex, aeroelasticity, blade-root blockage, and body shadowing are not modelled.
- **RCS:** `rcs_sqm` is the constant scene value (0.05 m²) and is split equally over the
  blade scatterers; the body echo is kept at the full scene RCS. This is a documented
  simplification, not a calibrated RCS budget.
- **Aliasing:** the physical tip Doppler is about ±1.89 kHz, but the S2 slow-time grid is
  fs_slow = 1000 Hz (Nyquist ±500 Hz). The third harmonic and the tip extreme alias. The
  metrics report the physical bound and the observed features separately.
- **Range bin:** features use the median target delay bin (same rule as the Phase 1 demo);
  target migration across bins over the CPI is not compensated.
- **Noise:** the noise variance is derived from the BODY echo only, so the rotor/no-rotor
  ablation uses exactly the same noise realisation and level. The total signal power grows
  when blades are added, but the receiver-noise model is held fixed for a fair ablation.
- **Sweeps:** RPM/pitch/radius sweeps use a 2 s L0 record to isolate the rotor parameter;
  the main ablation uses the full 10 s L2 record (thermal + IQ/CFO/SFO impairments).
- **Runtime:** wall-clock runtime is written to `run_log.json` and excluded from the
  reproducibility manifest; it is not part of the scientific result.
- **Scope:** only the official single-target `const_v` scenario. Multi-target rotor support
  is rejected explicitly.
- **Not included:** Sionna RT, PX4/Gazebo, KTH, or any measured data. Those belong to
  later phases; this experiment is SYNTHETIC and must be labelled as such.
- **Domain gap:** Domain gap: features are computed from a synthetic 5G-NR rotor model (fc 3.75 GHz, fs_slow 1000 Hz, f_BPF from scene.yaml). Real micro-UAV datasets (e.g., KTH) use 77 GHz FMCW — same physics, different radar. Never claim equivalence; KTH training is post-simulation-gate only.
