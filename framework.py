import numpy as np


def truncation_projection(w: np.ndarray) -> np.ndarray:
    """Applies the non-linear truncation projection operator (sigma) to map

    the unconstrained latent space vectors onto the physical unit cube [0, 1]^3.
    """
    return np.minimum(1.0, np.maximum(0.0, w))


def get_fao_alert_status(manifest_value: float) -> str:
    """Maps the manifest state value to standard FAO crop damage alert

    categories.
    """
    if 0.00 <= manifest_value <= 0.25:
        return "Baseline Vigilance"
    elif 0.26 <= manifest_value <= 0.60:
        return "Moderate Alert"
    elif 0.61 <= manifest_value <= 0.85:
        return "High Risk Warning"
    else:
        return "Saturation Outbreak"


def run_simulation(
    T: np.ndarray, w0: np.ndarray, iterations: int = 3
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Runs the discrete-time state-space recurrence engine:

    w_{t+1} = T * w_t
    v_t = sigma(w_t)
    """
    trajectory = []
    w_t = np.copy(w0)

    for t in range(iterations + 1):
        v_t = truncation_projection(w_t)
        trajectory.append((np.copy(w_t), np.copy(v_t)))
        if t < iterations:
            w_t = np.dot(T, w_t)

    return trajectory


if __name__ == "__main__":
    kebeles = ["Morsito", "Dubancho", "Lemo"]

    # Baseline vulnerability layers
    v_Env = np.array([0.75, 0.45, 0.20])
    v_Trans = np.array([0.30, 0.60, 0.40])

    # Compounding risk factors (Section 4.3)
    c1, c2 = 1.40, 1.10
    w0 = c1 * v_Env + c2 * v_Trans

    # Calibrated Transmission Matrix T (Section 4.4)
    T_baseline = np.array([[0.90, 0.10, 0.00], [0.05, 0.85, 0.10], [0.00, 0.15, 0.85]])

    print("--- Section 4.3 & 4.4: Baseline System Trajectory Traversal ---")
    print(f"Initial Latent Risk Vector (w0): {w0}\n")

    # Run 3-step simulation loop
    baseline_trajectory = run_simulation(T_baseline, w0, iterations=3)

    for t, (w, v) in enumerate(baseline_trajectory):
        print(f"Interval t = {t}:")
        print(f"  Latent (w):   [{w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}]")
        print(f"  Manifest (v): [{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}]")
        print("  FAO Statuses:")
        for i, name in enumerate(kebeles):
            print(f"    - {name}: {v[i]:.3f} ({get_fao_alert_status(v[i])})")
        print("-" * 60)

    # Local Sensitivity Perturbations (Section 4.6)
    print("\n--- Section 4.6: Local Sensitivity Analysis (t=3 Manifest States) ---")
    off_diag_mask = ~np.eye(3, dtype=bool)

    T_minus_20 = np.copy(T_baseline)
    T_minus_20[off_diag_mask] *= 0.80
    traj_minus_20 = run_simulation(T_minus_20, w0, iterations=3)

    T_plus_20 = np.copy(T_baseline)
    T_plus_20[off_diag_mask] *= 1.20
    traj_plus_20 = run_simulation(T_plus_20, w0, iterations=3)

    print(f"Baseline Matrix t=3 manifest: {baseline_trajectory[-1][1]}")
    print(f"-20% Spillovers t=3 manifest: {traj_minus_20[-1][1]}")
    print(f"+20% Spillovers t=3 manifest: {traj_plus_20[-1][1]}")

    # Higher-Dimensional Tensor Check (Section 6)
    print("\n--- Section 6: Higher-Dimensional Kronecker Extension Verification ---")
    TW = np.array([[0.95, 0.05], [0.10, 0.90]])
    T_Global = np.kron(T_baseline, TW)
    print(f"Global Multi-Layered Operator Shape: {T_Global.shape} (Expected 6x6)")
    print("Kronecker expansion generated successfully.")
