import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# --- 1. Define Bounded Jacobi Diffusion Simulation ---
def simulate_jacobi_paths(n_paths, n_steps, dt, kappa, z_bar, sigma, z0):
    """
    Simulates stochastic paths using the Bounded Jacobi diffusion process:
    dZ_t = kappa * (z_bar - Z_t)dt + sigma * sqrt(Z_t * (1 - Z_t)) dW_t
    """
    paths = np.zeros((n_paths, n_steps))
    paths[:, 0] = z0
    
    for t in range(1, n_steps):
        z_prev = paths[:, t-1]
        # Prevent negative values inside the sqrt boundary due to discrete dt
        z_safe = np.clip(z_prev, 0.001, 0.999) 
        
        # Euler-Maruyama discretization
        dW = np.random.normal(0, np.sqrt(dt), n_paths)
        drift = kappa * (z_bar - z_safe) * dt
        diffusion = sigma * np.sqrt(z_safe * (1 - z_safe)) * dW
        
        z_next = z_prev + drift + diffusion
        paths[:, t] = np.clip(z_next, 0.0, 1.0) # Strictly bounded [0, 1]
        
    return paths

def main():
    # Parameters from Paper Calibration (Section 10.2)
    N_PATHS = 1000
    N_STEPS = 168 # One week (168 hours)
    DT = 1.0

    # Node H (Wind-dominated)
    kappa_H, z_bar_H, sigma_H = 0.20, 0.40, 0.18
    # Node F (Solar-dominated)
    kappa_F, z_bar_F, sigma_F = 0.30, 0.45, 0.22 

    print(f"Simulating {N_PATHS} Monte Carlo paths...")
    paths_H = simulate_jacobi_paths(N_PATHS, N_STEPS, DT, kappa_H, z_bar_H, sigma_H, z0=0.40)
    paths_F_raw = simulate_jacobi_paths(N_PATHS, N_STEPS, DT, kappa_F, z_bar_F, sigma_F, z0=0.0) 

    # Apply deterministic diurnal envelope to Node F (Solar)
    diurnal_envelope = np.sin(np.linspace(0, 2 * np.pi, 24) - np.pi/2)
    diurnal_envelope = np.maximum(0, diurnal_envelope)
    weekly_envelope = np.tile(diurnal_envelope, 7) # Tile across 7 days
    paths_F = paths_F_raw * weekly_envelope

    # --- 2. Scenario Reduction using K-Means (1000 -> 12 representative paths) ---
    print("Applying K-Means clustering for scenario reduction...")
    n_representative = 12

    # Horizontally stack H and F paths to capture joint spatial correlation (rho)
    joint_paths = np.hstack((paths_H, paths_F))

    kmeans = KMeans(n_clusters=n_representative, random_state=42, n_init=10)
    kmeans.fit(joint_paths)

    # Extract the cluster centers (the 12 final representative paths)
    representative_joint = kmeans.cluster_centers_
    rep_paths_H = representative_joint[:, :N_STEPS]
    rep_paths_F = representative_joint[:, N_STEPS:]

    # Calculate probabilities/weights based on cluster distribution
    labels = kmeans.labels_
    weights = np.bincount(labels) / N_PATHS
    print("Scenario Probabilities:", np.round(weights, 3))

    # Save to CSV for MPC Scheduler ingestion
    np.savetxt("rep_paths_H.csv", rep_paths_H, delimiter=",")
    np.savetxt("rep_paths_F.csv", rep_paths_F, delimiter=",")
    np.savetxt("path_weights.csv", weights, delimiter=",")

    # --- 3. Plotting the Results for the Paper Appendix ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    for i in range(100): # Plot 100 background paths for visualization
        axes[0].plot(paths_H[i], color='gray', alpha=0.05)
    for i in range(n_representative):
        axes[0].plot(rep_paths_H[i], linewidth=2, label=f"Path {i+1} (w={weights[i]:.2f})")
    axes[0].set_title("Node H (Wind): 12 Representative Paths via Scenario Reduction")
    axes[0].set_ylabel("Capacity Factor (Z)")
    axes[0].set_ylim(0, 1)

    for i in range(100): 
        axes[1].plot(paths_F[i], color='gray', alpha=0.05)
    for i in range(n_representative):
        axes[1].plot(rep_paths_F[i], linewidth=2)
    axes[1].set_title("Node F (Solar with Envelope): 12 Representative Paths via Scenario Reduction")
    axes[1].set_ylabel("Capacity Factor (Z)")
    axes[1].set_xlabel("Hour of the Week")
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("scenario_reduction.png", dpi=300)
    print("Simulation complete. Assets saved.")

if __name__ == "__main__":
    main()
