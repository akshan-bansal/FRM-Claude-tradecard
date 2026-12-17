"""Zero-variance FX transfer model with a route-graph overlay.

Illustrative modelling only. No broker, order or trade is involved.

Model
-----
* Currencies are nodes. P[c] is the value of one unit of c in USD, so a
  consistent (arbitrage-free) rate for i -> j is P[i] / P[j].
* A transfer leg i -> j converts at that rate less a proportional fee FEE.
* A leg is LOCKED (forward or fixed rate: shock = 0) or FLOATING (spot:
  shock ~ N(0, SIGMA_DAILY^2 * T)).
* Value of a route = product of its legs. Log-value is the sum of leg terms.
* Drift d = E[log final value] - log initial value, relative to the
  fee-free, no-arbitrage ideal.
* Information graph: two routes USD -> JPY, a direct leg and an indirect
  path via EUR and GBP. ALPHA is the share of information (value) carried
  by the direct route. The composite overlay is
      C = ALPHA * logV_direct + (1 - ALPHA) * logV_indirect.

Checks
------
1. Holonomy: the log-rate sum around the cycle USD->EUR->GBP->JPY->USD is 0,
   so the rate graph carries no arbitrage structure.
2. Locked routes give zero variance of the route value and of the composite.
3. Floating routes give positive variance, which is the contrast case.
4. The structure drift is the fee gap between the indirect and direct routes.
"""

import math
import random
import statistics as st

P = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "JPY": 1.0 / 150.0}  # USD per unit
FEE = 0.0005          # 5 bp proportional fee per leg
SIGMA_DAILY = 0.006   # daily log-vol of floating legs (illustrative)
T_DAYS = 20           # horizon in days
ALPHA = 0.5           # information share carried by the direct route
N_PATHS = 20000
SEED = 1

DIRECT = ["USD", "JPY"]
INDIRECT = ["USD", "EUR", "GBP", "JPY"]


def leg_log(i, j, shock):
    return math.log(P[i] / P[j]) + math.log(1.0 - FEE) + shock


def route_log(path, shocks):
    legs = zip(path, path[1:])
    return sum(leg_log(a, b, s) for (a, b), s in zip(legs, shocks))


def holonomy_cycle():
    cycle = ["USD", "EUR", "GBP", "JPY", "USD"]
    return sum(math.log(P[a] / P[b]) for a, b in zip(cycle, cycle[1:]))


def simulate(locked, seed=SEED):
    rnd = random.Random(seed)
    sd = SIGMA_DAILY * math.sqrt(T_DAYS)

    def shocks(k):
        return [0.0] * k if locked else [rnd.gauss(0.0, sd) for _ in range(k)]

    ld, li, comp = [], [], []
    for _ in range(N_PATHS):
        d = route_log(DIRECT, shocks(len(DIRECT) - 1))
        i = route_log(INDIRECT, shocks(len(INDIRECT) - 1))
        ld.append(d)
        li.append(i)
        comp.append(ALPHA * d + (1.0 - ALPHA) * i)
    return ld, li, comp


IDEAL_LOG = math.log(P["USD"] / P["JPY"])  # fee-free, no-arbitrage log-rate


def report(label, ld, li, comp):
    print(f"{label}")
    print(f"  var(direct route)   = {st.pvariance(ld):.3e}")
    print(f"  var(indirect route) = {st.pvariance(li):.3e}")
    print(f"  var(composite)      = {st.pvariance(comp):.3e}")
    print(f"  mean drift direct   = {st.fmean(ld) - IDEAL_LOG:+.6f}")
    print(f"  mean drift indirect = {st.fmean(li) - IDEAL_LOG:+.6f}")
    print(f"  mean drift composite= {st.fmean(comp) - IDEAL_LOG:+.6f}")


def main():
    print(f"Holonomy around cycle (should be 0): {holonomy_cycle():.3e}")
    print(f"Ideal drift (fee-free): 0\n")

    ld, li, comp = simulate(locked=True)
    report("LOCKED legs (forward / fixed rate)", ld, li, comp)
    print()

    ld, li, comp = simulate(locked=False)
    report("FLOATING legs (spot)", ld, li, comp)
    print()

    fee_gap = (len(INDIRECT) - len(DIRECT)) * math.log(1.0 - FEE)
    ld, li, comp = simulate(locked=True)
    print("Structure drift (locked): indirect minus direct")
    print(f"  analytic  = {fee_gap:+.6f}")
    print(f"  simulated = {st.fmean(li) - st.fmean(ld):+.6f}")
    print(f"Composite drift (locked) = ALPHA*direct + (1-ALPHA)*indirect = "
          f"{st.fmean(comp) - IDEAL_LOG:+.6f}")


if __name__ == "__main__":
    main()
