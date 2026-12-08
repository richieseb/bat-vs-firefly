# Bat Algorithm vs Firefly Algorithm: Comparative Analysis Dashboard

Nature Inspired Computing (NIC) project. An interactive **Plotly Dash** dashboard that compares
the **Bat Algorithm (BA)** and the **Firefly Algorithm (FA)** on standard benchmark functions,
with a live 2D simulation and a statistical comparison.

**Live demo:** https://bat-vs-firefly-1.onrender.com/

![Simulation](screenshots/simulation.png)

## Algorithms
| | Bat Algorithm | Firefly Algorithm |
|---|---|---|
| Inspiration | Echolocation of micro-bats | Flashing light and mutual attraction of fireflies |
| Movement | Frequency-tuned velocity update, plus a local random walk around the best solution | Each firefly moves towards every brighter firefly; attraction fades with distance |
| Exploration / exploitation | Loudness decreases and pulse rate increases as bats close in on prey | Random step size decays over the iterations |
| Parameters | min/max frequency, loudness A0, pulse rate r0, alpha, gamma | randomness alpha, attractiveness beta0, light absorption gamma |
| Cost per iteration | O(n) | O(n²) (pairwise comparisons) |

## Benchmark functions
| Function | Type | Search range | Global minimum |
|---|---|---|---|
| Sphere | Unimodal | [-5.12, 5.12] | 0 |
| Rosenbrock | Unimodal (narrow valley) | [-5, 10] | 0 |
| Rastrigin | Multimodal | [-5.12, 5.12] | 0 |
| Ackley | Multimodal | [-32.768, 32.768] | 0 |
| Griewank | Multimodal | [-600, 600] | 0 |

## Basis of comparison
- **Same problem:** both algorithms optimise the same function and dimension.
- **Same budget:** population × (iterations + 1) function evaluations for both.
- **Many runs:** 20 independent runs per algorithm and function, with a fixed seed per run so results are reproducible.
- **Metrics:** mean, standard deviation, best and worst final fitness; convergence speed; runtime per run.
- **Statistical test:** Wilcoxon rank-sum (Mann-Whitney U) test at the 5% level. The algorithm with the lower mean wins only if the difference is significant; otherwise it is a tie.

## Dashboard features
1. **Live simulation (2D):** both swarms move over a contour plot of the chosen function, with Play/Pause and an iteration slider.
2. **Benchmark comparison:** results table with p-values and winners, a win/tie/loss summary, convergence curves (median with IQR band, log scale), box plots of final fitness, and a runtime chart.
3. **Sidebar:** every algorithm parameter can be changed.

![Results](screenshots/results.png)
![Convergence](screenshots/convergence.png)

## Results (dimension 10, 20 runs, population 30, 200 iterations)
| Function | Bat mean | Firefly mean | p-value | Winner |
|---|---|---|---|---|
| Sphere | 6.869e-02 | 2.750e-03 | < 0.001 | Firefly |
| Rosenbrock | 6.842e+01 | 3.324e+01 | 0.0009 | Firefly |
| Rastrigin | 7.381e+01 | 3.729e+01 | < 0.001 | Firefly |
| Ackley | 3.649e+00 | 1.713e+00 | < 0.001 | Firefly |
| Griewank | 1.233e+00 | 8.032e-01 | < 0.001 | Firefly |

Firefly reaches better solutions on every function, but it is about 13 times slower per run
(0.114 s vs 0.009 s), because of its pairwise comparisons. Bat is faster but tends to converge
early to a worse solution.

_Replace these numbers with your own run if they differ._

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:8050.

## Deployment
Deployed on Render as a Python web service.
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:server --workers 1 --threads 4 --timeout 120`

## Project structure
```
app.py            # benchmark functions, both algorithms, and the Dash dashboard
requirements.txt  # dependencies
Procfile          # start command for hosting platforms
screenshots/      # images used in this README
```

## Tech stack
Python, NumPy, SciPy, Plotly Dash
