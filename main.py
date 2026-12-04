"""
Smart Placement of Emergency Drinking-Water Stations Using PSO

Reconstructed from the user's seminar presentation:
- 6 campus demand locations
- 2 water stations
- 20 particles, 50 iterations
- w = 0.5, c1 = c2 = 1.5
- search bounds: [1, 9]
- objective: minimize population-weighted distance to the nearest station

The fixed seed (7) is an inferred reproducibility setting: it reproduces the
presentation's reported initial best cost (~684.9) and final PSO cost (~620.3).
It is not explicitly printed in the presentation.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# 1. PROJECT SETTINGS
# ---------------------------------------------------------------------
RANDOM_SEED = 7
NUM_STATIONS = 2
NUM_PARTICLES = 20
NUM_ITERATIONS = 50

W = 0.5
C1 = 1.5
C2 = 1.5

LOWER_BOUND = 1.0
UPPER_BOUND = 9.0

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "campus_locations.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


# ---------------------------------------------------------------------
# 2. CAMPUS DATA
# ---------------------------------------------------------------------
# The coordinates and population values are transcribed from slide 4.
LOCATION_NAMES = [
    "A - Main Gate",
    "B - Library",
    "C - Hostel",
    "D - Canteen",
    "E - Auditorium",
    "F - Sports Ground",
]


def load_campus_data():
    """Load coordinates and population weights from the project CSV."""
    data = np.genfromtxt(DATA_FILE, delimiter=",", names=True, dtype=None,
                         encoding="utf-8")
    points = np.column_stack((data["X"], data["Y"])).astype(float)
    people = np.asarray(data["People"], dtype=float)
    names = np.asarray(data["Location"], dtype=str)
    return points, people, names


# ---------------------------------------------------------------------
# 3. FITNESS / OBJECTIVE FUNCTION
# ---------------------------------------------------------------------
def fitness(stations, points, people):
    """
    Calculate total population-weighted distance to the nearest station.

    For each campus location:
        nearest_distance = minimum Euclidean distance to either station
        contribution = population * nearest_distance

    The objective is to minimize the sum of all contributions.
    """
    distances = np.linalg.norm(
        points[:, np.newaxis, :] - stations[np.newaxis, :, :],
        axis=2
    )
    nearest_distances = np.min(distances, axis=1)
    return float(np.sum(people * nearest_distances))


# ---------------------------------------------------------------------
# 4. PARTICLE SWARM OPTIMIZATION
# ---------------------------------------------------------------------
def run_pso(points, people):
    """Run PSO using the parameters shown in the seminar presentation."""
    # Legacy NumPy random sequence is used to make the reconstructed result
    # reproducible and to match the presentation's reported costs.
    np.random.seed(RANDOM_SEED)

    # Each particle represents two station coordinates: shape (2, 2).
    particles = np.random.uniform(
        LOWER_BOUND, UPPER_BOUND,
        size=(NUM_PARTICLES, NUM_STATIONS, 2)
    )

    # Initial velocities are zero in this reconstruction.
    velocities = np.zeros_like(particles)

    # Evaluate the initial swarm and initialize personal bests.
    personal_best = particles.copy()
    personal_best_cost = np.array([
        fitness(particle, points, people) for particle in particles
    ])

    best_particle_index = np.argmin(personal_best_cost)
    global_best = personal_best[best_particle_index].copy()
    global_best_cost = personal_best_cost[best_particle_index]

    initial_best_cost = float(global_best_cost)
    convergence_history = [initial_best_cost]

    # Main PSO loop. The update equation follows the presentation.
    for _ in range(NUM_ITERATIONS):
        for i in range(NUM_PARTICLES):
            r1 = np.random.rand(NUM_STATIONS, 2)
            r2 = np.random.rand(NUM_STATIONS, 2)

            velocities[i] = (
                W * velocities[i]
                + C1 * r1 * (personal_best[i] - particles[i])
                + C2 * r2 * (global_best - particles[i])
            )

            particles[i] += velocities[i]
            particles[i] = np.clip(
                particles[i], LOWER_BOUND, UPPER_BOUND
            )

            current_cost = fitness(particles[i], points, people)

            if current_cost < personal_best_cost[i]:
                personal_best[i] = particles[i].copy()
                personal_best_cost[i] = current_cost

                if current_cost < global_best_cost:
                    global_best = personal_best[i].copy()
                    global_best_cost = current_cost

        convergence_history.append(float(global_best_cost))

    return (
        global_best,
        float(global_best_cost),
        initial_best_cost,
        convergence_history,
    )


# ---------------------------------------------------------------------
# 5. EXHAUSTIVE CHECK OF STATION PAIRS AT DEMAND LOCATIONS
# ---------------------------------------------------------------------
def exhaustive_demand_point_check(points, people, names):
    """
    Check all pairs chosen from the six demand locations.

    This is a limited benchmark over C(6, 2) = 15 pairs. It is not a proof
    of the continuous-coordinate global optimum.
    """
    best_cost = float("inf")
    best_pair = None

    for pair in combinations(range(len(points)), NUM_STATIONS):
        candidate_stations = points[list(pair)]
        candidate_cost = fitness(candidate_stations, points, people)

        if candidate_cost < best_cost:
            best_cost = candidate_cost
            best_pair = pair

    return best_pair, best_cost


# ---------------------------------------------------------------------
# 6. REPORT ASSIGNMENTS AND DISTANCES
# ---------------------------------------------------------------------
def print_location_assignments(stations, points, people, names):
    """Print each location's nearest station and weighted distance."""
    print("\nLocation-wise assignment")
    print("-" * 72)
    print(f"{'Location':<22}{'People':>8}{'Nearest':>12}"
          f"{'Distance':>13}{'Weighted':>15}")

    distances = np.linalg.norm(
        points[:, np.newaxis, :] - stations[np.newaxis, :, :],
        axis=2
    )

    for i, name in enumerate(names):
        station_index = int(np.argmin(distances[i]))
        distance = float(distances[i, station_index])
        weighted = float(people[i] * distance)
        print(f"{name:<22}{people[i]:>8.0f}"
              f"{'S' + str(station_index + 1):>12}"
              f"{distance:>13.2f}{weighted:>15.2f}")


# ---------------------------------------------------------------------
# 7. VISUALIZATIONS
# ---------------------------------------------------------------------
def create_visualizations(points, people, names, stations, history):
    """Save a campus placement map and a PSO convergence graph."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Campus map
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        points[:, 0], points[:, 1],
        s=people * 5,
        c="royalblue",
        alpha=0.75,
        edgecolors="black",
        label="Campus locations (size = population)"
    )

    for x, y, name in zip(points[:, 0], points[:, 1], names):
        ax.annotate(
            name.split(" - ")[0],
            (x, y),
            xytext=(7, 7),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold"
        )

    ax.scatter(
        stations[:, 0], stations[:, 1],
        marker="s", s=180, c="crimson",
        edgecolors="black", label="Optimized water stations",
        zorder=5
    )

    for index, (x, y) in enumerate(stations):
        ax.annotate(
            f"S{index + 1}",
            (x, y),
            xytext=(7, -14),
            textcoords="offset points",
            color="darkred",
            fontweight="bold"
        )

    ax.set_title("PSO-Based Emergency Water-Station Placement")
    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks(range(0, 11, 2))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "campus_station_placement.png", dpi=300)
    plt.close(fig)

    # Convergence graph
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        range(len(history)), history,
        linewidth=2.5, marker="o", markersize=3,
        label="Global best cost"
    )
    ax.set_title("PSO Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Population-weighted distance (lower is better)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pso_convergence.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------
# 8. MAIN PROGRAM
# ---------------------------------------------------------------------
def main():
    points, people, names = load_campus_data()

    stations, final_cost, initial_cost, history = run_pso(points, people)
    best_pair, benchmark_cost = exhaustive_demand_point_check(
        points, people, names
    )

    print("=" * 72)
    print("SMART PLACEMENT OF EMERGENCY DRINKING-WATER STATIONS USING PSO")
    print("=" * 72)
    print(f"Random seed                  : {RANDOM_SEED}")
    print(f"Number of stations           : {NUM_STATIONS}")
    print(f"Number of particles          : {NUM_PARTICLES}")
    print(f"Number of iterations         : {NUM_ITERATIONS}")
    print(f"Inertia weight (w)           : {W}")
    print(f"Personal coefficient (c1)    : {C1}")
    print(f"Social coefficient (c2)      : {C2}")

    print("\nPSO RESULTS")
    print("-" * 72)
    print(f"Best random starting cost    : {initial_cost:.1f}")
    print(f"Final PSO cost               : {final_cost:.1f}")
    print("\nOptimized station coordinates:")
    for i, (x, y) in enumerate(stations):
        print(f"  Station {i + 1}: ({x:.2f}, {y:.2f})")

    print_location_assignments(stations, points, people, names)

    print("\nDEMAND-POINT PAIR BENCHMARK")
    print("-" * 72)
    print("Best pair among the 15 pairs of existing demand locations:")
    for index in best_pair:
        print(f"  {names[index]} at ({points[index, 0]:.0f}, "
              f"{points[index, 1]:.0f})")
    print(f"Benchmark cost                : {benchmark_cost:.1f}")

    gap_percent = (final_cost - benchmark_cost) / benchmark_cost * 100
    print(f"PSO gap above this benchmark  : {gap_percent:.2f}%")

    create_visualizations(points, people, names, stations, history)
    print("\nVisualizations saved in the 'outputs' folder:")
    print("  outputs/campus_station_placement.png")
    print("  outputs/pso_convergence.png")
    print("\nProgram completed successfully.")


if __name__ == "__main__":
    main()
