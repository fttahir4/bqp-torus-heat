# BQP take-home: heat on a curved shell

Heat spreading on a torus-shaped shell, solved two ways: a classical matrix exponential (the reference), and variational imaginary-time evolution (VarQITE, McLachlan principle) with a hardware-efficient layered ansatz, simulated on a statevector. The goal is to find where VarQITE stops being accurate, how its cost grows, and whether it brings any advantage.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
pytest -v                        # 34 tests + 2 reference tests if configured
python src/make_all.py --quick   # small settings, about a minute, to check everything runs
python src/make_all.py           # full run: every table and figure in the report (about 30 min)
python src/make_all.py --plots   # only redraw figures and tables from results/
```

`src/make_all.py` is the one script that regenerates every number, table (`results/tables.md`, plus the raw CSVs) and figure (`figures/`) in the report. Everything uses fixed random seeds, so reruns give the same numbers; only the wall-clock times change with the machine.

## Files

| File | What it does |
|---|---|
| `src/mesh.py` | Torus vertices and triangles (vertex (a, b) is number a·n_φ + b) |
| `src/laplacian.py` | Cotangent weights W, lumped masses m, and S = M^(-1/2) W M^(-1/2) |
| `src/classical.py` | Starting hot spot, exact reference e^(−sS)ψ(0), heat fraction, norm retention |
| `src/circuit.py` | Statevector simulator, RY/CNOT layered ansatz, exact derivatives |
| `src/varqite.py` | Loading ψ(0) into the circuit, McLachlan steps (Euler and RK4), norm tracking |
| `src/costs.py` | Pauli term counting for S, and a hardware measurement-count model |
| `src/experiments.py` | Runs the classical baseline, the VarQITE sweep and the cost table |
| `src/figures.py` | Draws the 5 figures and writes `results/tables.md` |
| `src/make_all.py` | Runs everything |
| `tests/` | Seven test files, including supplied-reference validation |

## Choices made where the brief leaves room

- **Gaussian width 0.3** is read as the standard deviation: u(0) = exp(−d²/(2·0.3²)).
- **Distance** (for the hot spot and the "within distance 1" fraction) is straight-line 3D distance.
- **Source point** is (R + 1, 0, 0) = (4, 0, 0) exactly as written. For β = 0.2 the surface there is at (4.2, 0, 0), so the source sits 0.2 inside the tube.
- **Meshes for VarQITE** have n_θ·n_φ a power of 2 (16 to 1024 vertices, 4 to 10 qubits), so no padding is needed.
- **Ansatz**: one RY layer, then L × (CNOT ladder, RY layer). Only real amplitudes, which suits the real ψ. Angles: p = q(L + 1).
- **Given method**: Euler steps of Δs = 0.01. **Alternative**: RK4 with Δs = 0.002.
- **Accurate** means both quantities within 0.01 of the reference at both s = 0.1 and s = 1.
- The mesh and operator were implemented from the brief and later checked against the supplied reference package. All eight classical cases agree within numerical precision.

## Supplied reference validation

Extract the original BQP package locally and set the path to its `candidate` folder:

```bash
BQP_REFERENCE_DIR=/path/to/candidate pytest -q
```

All 36 tests passed with the supplied package. Without it, the two reference tests are skipped. The original package is not redistributed here.

## Report and AI-use log

- [Report (PDF)](docs/report.pdf)
- [Report (LaTeX)](docs/report.tex)
- [Report (Markdown)](docs/report.md)
- [AI-use log](AI_USE_LOG.md)

To compile the report locally, run `cd docs` and `pdflatex report.tex` twice. The figures are in the sibling `figures/` directory.
