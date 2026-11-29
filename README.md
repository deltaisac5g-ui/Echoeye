# EchoEye

EchoEye is a research prototype for **passive bistatic 5G NR ISAC** (Integrated Sensing and Communication) radar used for drone detection and classification. It treats a 5G NR base station as a non-cooperative transmitter and uses a separate passive receiver to detect and classify targets from the reflected signal.

The project is written in Python 3.11 and runs on CPU only (no MATLAB).

Key configuration:

- **Carrier frequency:** 3.75 GHz (n78)
- **Bandwidth:** 100 MHz
- **Seed:** 42 (same seed reproduces the same results)

The codebase and experiments are under active development; stages and results will keep evolving.

## Repository layout

| Path | Contents |
|---|---|
| `configs/` | `scene.yaml` (scenario contract), `nr_config.yaml`, `realism.yaml` |
| `src/echoeye/` | Library code: `motion/`, `nr/`, `channel/`, `dsp/`, `realism/`, `detection/`, `microdoppler/`, `datasets/` |
| `experiments/` | Experiment configs, metrics, and figures (`E06`, `E07`, `E07b`) |
| `results/` | Outputs of runs (`s8`, `s8_ca`, `s8_os`) |
| `tests/` | Pytest suite |
| `tools/` | Demo scripts, experiment runners, download/verify helpers |
| `docs/` | Phase reports and supporting notes |
| `data/` | `raw/` (external inputs), `processed/` (generated artifacts), `manifests/` |

## Setup

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Alternative: `run_tests.bat` and `run_all.bat` create and populate `.venv` automatically if it is missing.

## Running

```bash
# Full local pipeline: venv -> IQ generation -> test suite -> stage demos
run_all.bat

# Acceptance tests
python -m pytest tests/ -q
# or
run_tests.bat

# A few main entry points
python tools/demo_s6_dsp.py                 # DSP demo
python tools/demo_s7_range_doppler.py       # range–Doppler demo
python tools/demo_s8_cfar.py                # CFAR demo
python tools/demo_s9_microdoppler.py        # micro-Doppler demo
python tools/run_e06_rotor.py --config experiments/E06/config.yaml
python tools/verify_battery.py              # checks recorded artifacts and numbers
```

## Data notes

- **Large files are not committed.** The `.gitignore` excludes `data/raw/`, `data/interim/`, and the large IQ records (`*.h5`, including `data/processed/iq*.h5`), as well as `.venv/`, `__pycache__/`, and `.pytest_cache/`. IQ files are regenerated deterministically from seed 42 (same seed → same bytes), so they do not need to live in git.
- **SYNTHETIC vs. MEASURED data are kept separate.** Synthetic data comes from the simulation chain and local experiments (e.g., the rotor experiment E06). Measured data comes from external datasets (KTH, St Andrews) and is kept under `data/processed/kth/` and `data/processed/st_andrews/` with its own experiments (`E07`, `E07b`). Do not mix the two when reporting results.
- `data/processed/iq*.h5` and some experiment caches are recreated on demand by the runners and demos.

## Documentation

| Document | Contents |
|---|---|
| `GUIDE.md` | Working guide |
| `AGENTS.md` | Project rules for contributors |
| `KNOWN_ISSUES.md` | Open items and known limitations |
| `HANDOVER_S*.md` | Per-stage handover notes |
| `docs/phase3/` | Phase reports and dataset triage notes |
