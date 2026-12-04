# Smart Placement of Emergency Drinking-Water Stations Using PSO

A reproducible Python reconstruction of the Particle Swarm Optimization (PSO) seminar project, based on the supplied presentation.

## Project overview

This project studies where to place **two emergency drinking-water stations** for six campus locations. Each location has an X-Y coordinate and a population estimate. Every location is assigned to its nearest station.

The objective is to minimize total population-weighted Euclidean distance:

\[
\text{Cost}=\sum_i \text{Population}_i \times
\min_j\left\| \text{Location}_i-\text{Station}_j \right\|_2
\]

A lower cost indicates a better placement under this simplified model.

## Dataset

The dataset is in `data/campus_locations.csv` and is transcribed from the seminar presentation.

| Location | X | Y | People |
|---|---:|---:|---:|
| A – Main Gate | 1 | 1 | 40 |
| B – Library | 2 | 5 | 30 |
| C – Hostel | 5 | 2 | 50 |
| D – Canteen | 6 | 6 | 70 |
| E – Auditorium | 8 | 3 | 60 |
| F – Sports Ground | 9 | 7 | 40 |

## PSO settings

| Parameter | Value |
|---|---:|
| Number of stations | 2 |
| Number of particles | 20 |
| Iterations | 50 |
| Inertia weight (`w`) | 0.5 |
| Personal coefficient (`c1`) | 1.5 |
| Social coefficient (`c2`) | 1.5 |
| Coordinate bounds | 1 to 9 |
| Random seed | 7 |

**Reconstruction note:** The presentation states that a fixed random seed was used but does not show its value or the full initialization code. Seed `7` with zero-initialized velocities reproduces the presentation's reported initial best cost (about 684.9) and final PSO cost (about 620.3) using the reconstructed implementation. This is an inferred reproducibility setting, not a confirmed recovery of the friend's original source file.

## Reported and reconstructed results

The reconstructed implementation is designed to reproduce these values to one decimal place:

| Result | Presentation | Reconstructed run |
|---|---:|---:|
| Best initial swarm cost | 684.9 | 684.9 |
| Final PSO cost | 620.3 | 620.3 |
| Best pair among existing demand points | 604.8 | 604.8 |

The reconstructed PSO station coordinates are approximately:

- Station 1: (6.67, 5.64)
- Station 2: (3.42, 2.26)

The station order can be swapped without changing the solution.

The 604.8 benchmark is found by checking all 15 pairs formed by choosing two of the six existing demand points. It is a **discrete demand-point benchmark**, not a proof of the global optimum over every possible continuous coordinate.

## Requirements

- Python 3
- NumPy
- Matplotlib

## Run the project

Open this folder in Visual Studio Code.

In the VS Code terminal, run:

```bash
python --version
python -m pip install -r requirements.txt
python main.py
```

On some systems, use `py` instead of `python`:

```bash
py --version
py -m pip install -r requirements.txt
py main.py
```

The program prints the optimized station locations, objective values, nearest-station assignments and the demand-point benchmark.

## Output files

After running the program, two figures are generated in `outputs/`:

- `campus_station_placement.png` – campus locations and optimized stations.
- `pso_convergence.png` – best objective value over the iterations.

## Project structure

```text
water_station_pso_github/
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── campus_locations.csv
└── outputs/
    └── (figures generated when the program runs)
```

## Methodology and limitations

The program uses Euclidean distance in a two-dimensional coordinate plane and weights each location's nearest-station distance by its population. It does not model road networks, walking paths, station capacity, installation costs, plumbing, or maintenance constraints. Therefore, the coordinates are mathematical placement suggestions within the simplified seminar model, not surveyed real-world installation coordinates.

PSO is stochastic in general. The fixed seed makes this reconstructed implementation repeatable in a compatible NumPy environment, but it does not establish that the original friend's code was identical.

## Source basis

The data, objective function, PSO coefficients, swarm size, iteration count, worked example and reported result values are transcribed from the supplied seminar presentation, *Smart Placement of Emergency Drinking-Water Stations Using Particle Swarm Optimization*.
