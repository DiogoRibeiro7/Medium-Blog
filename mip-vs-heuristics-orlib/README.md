# Mixed-integer programming against heuristics on 94 OR-Library instances

Companion code for a Medium article that asks when exact optimisation pays. Three classic problems from J. E. Beasley's OR-Library are each solved three ways: a constructive greedy heuristic, an improvement heuristic (Beasley's Lagrangian heuristic for set covering, local search for facility location and generalised assignment), and the open-source HiGHS mixed-integer solver on one thread with a limit of 2,000 branch-and-bound nodes. The finding: **the solver's root node, before any branching, found a solution at least as good as the better heuristic on all 94 instances, and strictly better on 66. Within the node limit it reached the optimal or best known value on 88 and proved optimality on 68. What the solver could not always deliver was the proof: on the 20 large set covering instances and the 6 tightly constrained assignment problems it found the best known solutions, or came within 0.9% of them, but the bound would not close.**

## What it finds

All numbers below are from `output.txt`, except the seconds, which are from `timings.txt`.

- **Set covering (55 instances, 200 to 1,000 rows, 1,000 to 10,000 columns).** Chvátal's greedy is 3.5% to 15.8% above the best known value on average by set, Beasley's Lagrangian heuristic 0.04% to 8.7%. HiGHS's root node is 0.00% to 1.54% above, and after 2,000 nodes every one of the 55 instances is at its best known value. The 35 instances of sets 4, 5, A, B and C are proved optimal, 26 of them at the root. The 20 of sets NRE to NRH are not: their LP bounds are 7.7% to 39.7% below the best known values.
- **Facility location (15 instances, 16 to 100 facilities, 50 to 1,000 customers).** Greedy ADD is within 0.4% on the small sets and 3.1% on average on capa, capb and capc. Local search reaches the optimum on 8 of 15. The strong formulation's LP bound equals the optimum on 14 instances, and the solver proves all 15 at the root.
- **Generalised assignment (24 instances, types A to D, 5 to 20 agents, 100 or 200 jobs).** The regret heuristic MTHG is 0.01% (type A) to 10.1% (type D) above on average, local search 0.01% to 6.8%. The solver proves types A to C (18 instances, 10 at the root, up to 1,263 nodes) and stops on all six type D problems 0.05% to 0.86% above the best known values, although their LP bounds are only 0.05% to 0.77% below.
- **Bounds.** The Lagrangian bound of the set covering heuristic is below the LP bound on every instance, by 0.01 to 2.9 points of the best known value.
- **Instance structure.** Chvátal's guarantee allows the greedy to cost H(d) times the LP bound, 2.93 to 5.46 here. The worst observed ratio is 2.007 (set NRF) and the worst against the best known value 1.214. The sets with large LP gaps are the denser ones (B, NRE, NRF, NRH, 5% to 20% of row-column pairs), plus the large NRG set. In type D assignment problems cost and resource use are almost perfectly inversely correlated (−0.98 on average), and two of the six published type D values are proven optima. At the node limit the solver's bound is below the published lower bound on all six.
- **Facility location optima** open 4 to 15 facilities. Local search ends with a different number of facilities from the optimum on six of the 15 instances.
- **Time** (one thread, on the machine that produced `timings.txt`). The heuristics take a median of 0.62 seconds on set covering (2.67 at most) and hundredths of a second on the other two problems. The solver finds a solution as good as the better heuristic after a median of 0.16, 0.01 and 0.06 seconds (8.4, 15.7 and 1.3 at most), and its full 2,000-node runs take up to 171 seconds.

## Data

J. E. Beasley's OR-Library (Beasley 1990, MIT licence), read from GitHub copies pinned to commits because the OR-Library site could not be reached from the retrieval environment, registered as external references in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) (`orlib-set-covering`, `orlib-uncapacitated-facility-location`, `orlib-generalised-assignment`) and pinned with sizes and SHA-256 digests in [`data_sources/mip-vs-heuristics-orlib.json`](../data_sources/mip-vs-heuristics-orlib.json). `analysis.py` downloads each file once into `.cache/` (not committed), tries the mirror if the first URL fails, and stops if a byte differs.

- **Set covering**: scp41 to scp410 and scp51 to scp510 (Balas and Ho 1980), scpa to scpc (Beasley 1987), scpnre to scpnrh (Beasley 1990b). Best known values from the list compiled in charlyisidore/scp.
- **Uncapacitated facility location**: cap71 to cap134 and capa, capb, capc (Beasley 1993), capacities ignored. Optimal values from UflLib's optimal assignments, which `analysis.py` re-evaluates before using.
- **Generalised assignment**: gapa to gapd (Chu and Beasley 1997), as minimisation problems, checked number by number against a second copy. Best known values are the upper bounds compiled in rafaelmartinelli/AssignmentProblems.jl.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # parsers, heuristics and solver against enumeration on small instances
python analysis.py > output.txt           # everything, about 18 minutes on 2 cores; also writes timings.txt
python figures.py                         # figures/fig1 to fig3, from results/
python analysis.py --quick                # the first instance of each set, in results/quick/
python analysis.py --from-results         # reprint the report (and timings.txt) from results/
```

`analysis.py --workers N` sets the number of processes. The solver runs on one thread with a fixed seed and stops on a node limit, never on time (a 900-second guard is never reached), so `output.txt` does not depend on the machine's speed. Wall-clock seconds do, and they are kept in `timings.txt`, which the comparison ignores. The workflow `.github/workflows/mip-vs-heuristics-orlib.yml` runs the tests, reruns the study on the pull request, compares the new report with `output.txt` number by number (`check_output.py`: decimals within 0.02 or 2%, integers within 2 or 2%) and draws every figure.

## Design

- **Greedy.** Set covering: Chvátal (1979), the column with the lowest cost per newly covered row, then redundant columns removed, most expensive first. Facility location: ADD (Kuehn and Hamburger 1963), open the facility that lowers the total cost most until none does. Generalised assignment: MTHG (Martello and Toth 1981), the job whose best feasible agent beats its second best by most goes first, with four desirability measures (cost, weight, weight relative to capacity, cost times weight), the best result kept.
- **Improvement.** Set covering: Beasley's (1990b) Lagrangian heuristic, 1,000 subgradient iterations at most, the step halved after 30 without progress, a cover built from the Lagrangian costs every fifth iteration. Facility location: best-improvement local search over opening, closing and swapping facilities (Teitz and Bart 1968). Generalised assignment: best-improvement local search over shifting one job and swapping two.
- **Exact.** HiGHS 1.16.1 through highspy, one thread, seed 0, relative gap 0, node limit 2,000. Facility location uses the strong formulation (each assignment bounded by its facility's opening variable). Every improving solution is recorded with the node count at which it was found, and the bounds at 1, 10, 100, 1,000 and 2,000 nodes. The LP relaxation is solved separately. "Root" means solutions found before the first branching.
- **Measure.** Percentage above the optimal or best known value of the instance.

## Files

- **`analysis.py`**: download and digest check, parsers, the heuristics, the models, the solver with its callbacks, the report (with a section on instance structure, computed from the data files) and `timings.txt`.
- **`figures.py`**: the three figures.
- **`check_output.py`**: compares a rerun with `output.txt` within the tolerances above.
- **`tests/test_analysis.py`**: parsers on hand-written files, heuristics and solver against enumeration on random small instances, the report helpers, the digest check and the comparison tolerances.
- **`output.txt`**: the printed report. **`timings.txt`**: wall-clock seconds of the run that produced `output.txt`.

## References

- Balas, E. and Ho, A. (1980). Set covering algorithms using cutting planes, heuristics, and subgradient optimization: a computational study. *Mathematical Programming Study* 12, 37–60.
- Beasley, J. E. (1987). An algorithm for set covering problems. *European Journal of Operational Research* 31, 85–93.
- Beasley, J. E. (1990a). OR-Library: distributing test problems by electronic mail. *Journal of the Operational Research Society* 41(11), 1069–1072.
- Beasley, J. E. (1990b). A Lagrangian heuristic for set-covering problems. *Naval Research Logistics* 37(1), 151–164.
- Beasley, J. E. (1993). Lagrangean heuristics for location problems. *European Journal of Operational Research* 65, 383–399.
- Chu, P. C. and Beasley, J. E. (1997). A genetic algorithm for the generalised assignment problem. *Computers & Operations Research* 24(1), 17–23.
- Chvátal, V. (1979). A greedy heuristic for the set-covering problem. *Mathematics of Operations Research* 4(3), 233–235.
- Huangfu, Q. and Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation* 10, 119–142.
- Kuehn, A. A. and Hamburger, M. J. (1963). A heuristic program for locating warehouses. *Management Science* 9(4), 643–666.
- Martello, S. and Toth, P. (1981). An algorithm for the generalized assignment problem. In *Operational Research '81*, North-Holland, 589–603.
- Teitz, M. B. and Bart, P. (1968). Heuristic methods for estimating the generalized vertex median of a weighted graph. *Operations Research* 16(5), 955–961.
