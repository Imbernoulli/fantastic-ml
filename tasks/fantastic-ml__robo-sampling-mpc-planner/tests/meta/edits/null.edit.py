"""null baseline: the unmodified starter planner.

Predictive Sampling (Howell, Gileadi, Tunyasuvunakool, Zakka, Erez, Tassa,
"Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo", arXiv:2212.00541,
2022; the MuJoCo MPC planner). Reference implementation: vincekurtz/hydrax @
bd53d43d414e19557d38ee6c72613bf2e39fe834, hydrax/algs/predictive_sampling.py and
the receding-horizon loop of hydrax/alg_base.py (optimize / get_action).
PROVENANCE: faithful, no deviations; per-setting hyper-parameters from the tuning
protocol (same grid for every arm, dev episodes only).
"""
OPS = []
