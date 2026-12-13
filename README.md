# Apex 2.0 — PITWALL Racing Bot

Open-source release of **Apex 2.0** (`solver_ers.py`), a physics-based racing bot for [PITWALL](https://github.com/pitwall) (API v2).

## What's inside
- **Minimum-time racing line solver (`mlt2`)**: solves a minimum-curvature line and iteratively flattens corner curvature peaks using p-norm reweighting, keeping updates that reduce planned lap time.
- **Friction-circle speed profile**: forward (power/traction) and backward (braking) passes over an 8-level tyre grip ladder.
- **ERS deploy/harvest scheduler**: fixed-point battery schedule (`steady`, `spend`, `quali` modes) accounting for motor boost, off-brake harvesting, and DRS drag reduction.
- **Pure-pursuit + feed-forward control**: lookahead steering, curvature feed-forward, pedal inversion, DRS lookahead, and off-track recovery.

## Usage
Upload `apex_2_0.py` as your PITWALL bot (requires `numpy`).

## License
MIT
