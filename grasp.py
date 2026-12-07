# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Part 3: Reactive GRASP (Greedy Randomized Adaptive Search Procedure)
# Reference paper: Delmaire, Diaz, Fernandez & Ortega (1999)
#
# Solution representation: a list with one entry per district.
#   assignment[j] = the site that serves district j
#   A site is open if at least one district is assigned to it.
# =====================================================================

import os
import random
import time
import csv
from data_solver import read_data, transport_cost, FILE_NAME

# ----------------------- GRASP parameters (from the table) -----------------------
ALPHA_VALUES = [0.05, 0.15, 0.25, 0.35]   # candidate values of the RCL parameter
UPDATE_EVERY = 25                         # update alpha probabilities every 25 iterations
POWER = 8                                 # q_k = (f* / A_k) ^ 8
MAX_ITERATIONS = 150                      # GRASP iterations
NO_IMPROVE_LIMIT = 50                     # stop after 50 iterations without improvement
PENALTY = 1000000                         # 10^6 x (excess capacity)


# ---------------------------------------------------------------------
# Order of the districts by decreasing demand (selection sort)
# ---------------------------------------------------------------------
def zones_by_decreasing_demand(data):
    order = []
    for j in range(data["num_zones"]):
        order.append(j)
    n = len(order)
    for a in range(n - 1):
        best = a
        for b in range(a + 1, n):
            if data["demand"][order[b]] > data["demand"][order[best]]:
                best = b
        temp = order[a]
        order[a] = order[best]
        order[best] = temp
    return order


def copy_list(values):
    new_list = []
    for v in values:
        new_list.append(v)
    return new_list


# ---------------------------------------------------------------------
# Cost of a solution = fixed cost of open sites + transportation
#                      + 10^6 x total capacity excess
# Also returns the load of every site and the number of districts per site.
# ---------------------------------------------------------------------
def evaluate(data, assignment):
    num_sites = data["num_sites"]
    load = []
    count = []
    for i in range(num_sites):
        load.append(0.0)
        count.append(0)
    cost = 0.0
    for j in range(data["num_zones"]):
        i = assignment[j]
        load[i] = load[i] + data["demand"][j]
        count[i] = count[i] + 1
        cost = cost + transport_cost(data, i, j)
    for i in range(num_sites):
        if count[i] > 0:
            cost = cost + data["fixed_cost"][i]
        if load[i] > data["capacity"][i]:
            cost = cost + PENALTY * (load[i] - data["capacity"][i])
    return cost, load, count


# ---------------------------------------------------------------------
# Penalty of one site for a given load: 10^6 x (load - capacity) if the
# load is above the capacity, otherwise 0.
# Used by the local search moves so that every delta is the change of the
# full cost (fixed + transport + penalty).
# ---------------------------------------------------------------------
def site_penalty(data, i, site_load):
    if site_load > data["capacity"][i]:
        return PENALTY * (site_load - data["capacity"][i])
    return 0.0


# ---------------------------------------------------------------------
# Choose an alpha value with the current probabilities (roulette wheel)
# ---------------------------------------------------------------------
def choose_alpha_index(probabilities):
    r = random.random()
    cumulative = 0.0
    for k in range(len(probabilities)):
        cumulative = cumulative + probabilities[k]
        if r <= cumulative:
            return k
    return len(probabilities) - 1


# ---------------------------------------------------------------------
# Construction phase (table):
#   districts one by one in decreasing order of demand;
#   g(i) = transportation cost + (fixed cost of i if i is not yet open)
#   RCL = sites with enough remaining capacity and g(i) <= gmin + alpha (gmax - gmin)
#   choose one site of the RCL at random.
#   If no site has enough capacity: assign to the site with the most
#   remaining capacity (the penalty is added by evaluate()).
# ---------------------------------------------------------------------
def construct_solution(data, order, alpha):
    num_sites = data["num_sites"]
    remaining = []
    is_open = []
    for i in range(num_sites):
        remaining.append(data["capacity"][i])
        is_open.append(False)

    assignment = []
    for j in range(data["num_zones"]):
        assignment.append(-1)

    for k in range(len(order)):
        j = order[k]
        demand = data["demand"][j]

        # g(i) for every site with enough remaining capacity
        candidates = []
        g_values = []
        for i in range(num_sites):
            if remaining[i] >= demand:
                g = transport_cost(data, i, j)
                if not is_open[i]:
                    g = g + data["fixed_cost"][i]
                candidates.append(i)
                g_values.append(g)

        if len(candidates) > 0:
            g_min = g_values[0]
            g_max = g_values[0]
            for c in range(len(g_values)):
                if g_values[c] < g_min:
                    g_min = g_values[c]
                if g_values[c] > g_max:
                    g_max = g_values[c]
            threshold = g_min + alpha * (g_max - g_min)
            rcl = []
            for c in range(len(candidates)):
                if g_values[c] <= threshold:
                    rcl.append(candidates[c])
            chosen = rcl[random.randint(0, len(rcl) - 1)]
        else:
            chosen = 0
            for i in range(1, num_sites):
                if remaining[i] > remaining[chosen]:
                    chosen = i

        assignment[j] = chosen
        remaining[chosen] = remaining[chosen] - demand
        is_open[chosen] = True

    return assignment


# ---------------------------------------------------------------------
# Local search move 1 - Reassign: move one district to another site
# (open or closed) that has enough remaining capacity.
# Returns True if an improving move was applied.
# ---------------------------------------------------------------------
def try_reassign(data, assignment, load, count):
    for j in range(data["num_zones"]):
        old = assignment[j]
        demand = data["demand"][j]
        for new in range(data["num_sites"]):
            if new == old:
                continue
            if load[new] + demand > data["capacity"][new]:
                continue
            delta = transport_cost(data, new, j) - transport_cost(data, old, j)
            if count[new] == 0:
                delta = delta + data["fixed_cost"][new]          # opening a new site
            if count[old] == 1:
                delta = delta - data["fixed_cost"][old]          # old site becomes empty
            # change of the capacity penalty: the new site stays within its
            # capacity (checked above), so only the old site's penalty can change
            delta = delta + site_penalty(data, old, load[old] - demand) - site_penalty(data, old, load[old])
            if delta < -1e-9:
                assignment[j] = new
                load[old] = load[old] - demand
                load[new] = load[new] + demand
                count[old] = count[old] - 1
                count[new] = count[new] + 1
                return True
    return False


# ---------------------------------------------------------------------
# Local search move 2 - Swap: exchange the sites of two districts
# if both capacities remain respected.
# ---------------------------------------------------------------------
def try_swap(data, assignment, load, count):
    num_zones = data["num_zones"]
    for j1 in range(num_zones):
        for j2 in range(j1 + 1, num_zones):
            s1 = assignment[j1]
            s2 = assignment[j2]
            if s1 == s2:
                continue
            d1 = data["demand"][j1]
            d2 = data["demand"][j2]
            if load[s1] - d1 + d2 > data["capacity"][s1]:
                continue
            if load[s2] - d2 + d1 > data["capacity"][s2]:
                continue
            delta = (transport_cost(data, s2, j1) + transport_cost(data, s1, j2)
                     - transport_cost(data, s1, j1) - transport_cost(data, s2, j2))
            # change of the capacity penalty: after the swap both sites are
            # within capacity (checked above), so any penalty they had disappears
            delta = delta - site_penalty(data, s1, load[s1]) - site_penalty(data, s2, load[s2])
            if delta < -1e-9:
                assignment[j1] = s2
                assignment[j2] = s1
                load[s1] = load[s1] - d1 + d2
                load[s2] = load[s2] - d2 + d1
                return True
    return False


# ---------------------------------------------------------------------
# Local search move 3 - Close: close one open site and reassign its
# districts, in decreasing order of demand, to the cheapest open sites
# with enough capacity. The move is applied only if it lowers the cost.
# ---------------------------------------------------------------------
def try_close(data, assignment, load, count, order):
    num_sites = data["num_sites"]
    for s in range(num_sites):
        if count[s] == 0:
            continue
        temp_load = copy_list(load)
        new_assignment = copy_list(assignment)
        delta = -data["fixed_cost"][s]
        delta = delta - site_penalty(data, s, load[s])   # the closed site loses its penalty
        possible = True
        for k in range(len(order)):
            j = order[k]
            if assignment[j] != s:
                continue
            best_site = -1
            best_cost = 0.0
            for i in range(num_sites):
                if i == s or count[i] == 0:
                    continue                      # only the other open sites
                if temp_load[i] + data["demand"][j] > data["capacity"][i]:
                    continue
                c = transport_cost(data, i, j)
                if best_site == -1 or c < best_cost:
                    best_site = i
                    best_cost = c
            if best_site == -1:
                possible = False
                break
            new_assignment[j] = best_site
            temp_load[best_site] = temp_load[best_site] + data["demand"][j]
            delta = delta + best_cost - transport_cost(data, s, j)
        if possible and delta < -1e-9:
            for j in range(data["num_zones"]):
                assignment[j] = new_assignment[j]
            cost, new_load, new_count = evaluate(data, assignment)
            for i in range(num_sites):
                load[i] = new_load[i]
                count[i] = new_count[i]
            return True
    return False


# ---------------------------------------------------------------------
# Local search phase (first improvement):
# scan Reassign -> Swap -> Close; accept the first improving move and
# restart the scan from the beginning; stop when a full scan finds nothing.
# ---------------------------------------------------------------------
def local_search(data, assignment, order):
    cost, load, count = evaluate(data, assignment)
    improved = True
    while improved:
        improved = False
        if try_reassign(data, assignment, load, count):
            improved = True
        elif try_swap(data, assignment, load, count):
            improved = True
        elif try_close(data, assignment, load, count, order):
            improved = True
    cost, load, count = evaluate(data, assignment)
    return assignment, cost


# ---------------------------------------------------------------------
# Reactive alpha update: p_k = q_k / sum(q), q_k = (f* / A_k) ^ power  (power = 8 in the table)
# A_k = average cost of the solutions built with alpha value k
# ---------------------------------------------------------------------
def update_alpha_probabilities(best_cost, sum_cost, times_used, power):
    q = []
    total_q = 0.0
    for k in range(len(ALPHA_VALUES)):
        if times_used[k] > 0:
            average = sum_cost[k] / times_used[k]
            value = (best_cost / average) ** power
        else:
            value = 1.0          # assumption: a value never used keeps the maximum weight
        q.append(value)
        total_q = total_q + value
    probabilities = []
    for k in range(len(ALPHA_VALUES)):
        probabilities.append(q[k] / total_q)
    return probabilities


def open_sites_of(data, assignment):
    used = []
    for i in range(data["num_sites"]):
        used.append(False)
    for j in range(data["num_zones"]):
        used[assignment[j]] = True
    sites = []
    for i in range(data["num_sites"]):
        if used[i]:
            sites.append(i + 1)
    return sites


# ---------------------------------------------------------------------
# Main Reactive GRASP loop
# ---------------------------------------------------------------------
def run_grasp(data, max_iterations=MAX_ITERATIONS, no_improve_limit=NO_IMPROVE_LIMIT,
              update_every=UPDATE_EVERY, power=POWER, seed=None, show=True):
    if seed is not None:
        random.seed(seed)
    start_time = time.time()
    order = zones_by_decreasing_demand(data)

    probabilities = []
    sum_cost = []
    times_used = []
    for k in range(len(ALPHA_VALUES)):
        probabilities.append(1.0 / len(ALPHA_VALUES))     # equal probability at start
        sum_cost.append(0.0)
        times_used.append(0)

    best_assignment = None
    best_cost = -1.0
    no_improve = 0
    history = []

    for iteration in range(1, max_iterations + 1):
        k = choose_alpha_index(probabilities)
        alpha = ALPHA_VALUES[k]

        assignment = construct_solution(data, order, alpha)
        construction_cost, load, count = evaluate(data, assignment)
        assignment, cost = local_search(data, assignment, order)

        sum_cost[k] = sum_cost[k] + cost
        times_used[k] = times_used[k] + 1

        new_best = False
        if best_cost < 0 or cost < best_cost - 1e-9:
            best_cost = cost
            best_assignment = copy_list(assignment)
            new_best = True
            no_improve = 0
        else:
            no_improve = no_improve + 1

        new_best_text = ""
        if new_best:
            new_best_text = "YES"
        history.append({
            "iteration": iteration,
            "alpha": alpha,
            "construction_cost": round(construction_cost, 2),
            "after_local_search": round(cost, 2),
            "best_so_far": round(best_cost, 2),
            "open_sites": str(open_sites_of(data, assignment)),
            "p_0.05": round(probabilities[0], 4),
            "p_0.15": round(probabilities[1], 4),
            "p_0.25": round(probabilities[2], 4),
            "p_0.35": round(probabilities[3], 4),
            "new_best": new_best_text,
        })
        if show and new_best:
            print("Iteration", iteration, "(alpha =", alpha, ") -> new best cost",
                  round(best_cost, 2), "| open sites", open_sites_of(data, assignment))

        if iteration % update_every == 0:
            probabilities = update_alpha_probabilities(best_cost, sum_cost, times_used, power)

        if no_improve >= no_improve_limit:
            break

    run_time = time.time() - start_time
    return {
        "best_assignment": best_assignment,
        "best_cost": best_cost,
        "open_sites": open_sites_of(data, best_assignment),
        "iterations": len(history),
        "final_probabilities": probabilities,
        "history": history,
        "run_time": run_time,
    }


def save_history_csv(history, file_name):
    columns = ["iteration", "alpha", "construction_cost", "after_local_search",
               "best_so_far", "open_sites", "p_0.05", "p_0.15", "p_0.25", "p_0.35",
               "new_best"]
    with open(file_name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


# ---------------------------------------------------------------------
# Quick test: one Reactive GRASP run
# ---------------------------------------------------------------------
if __name__ == "__main__":
    data = read_data(FILE_NAME)
    result = run_grasp(data, seed=1)

    cost, load, count = evaluate(data, result["best_assignment"])
    excess = 0.0
    for i in range(data["num_sites"]):
        if load[i] > data["capacity"][i]:
            excess = excess + load[i] - data["capacity"][i]

    print()
    print("Open sites          :", result["open_sites"])
    print("Best total cost     :", round(result["best_cost"], 2))
    print("Capacity excess     :", excess, "tonnes")
    print("Iterations performed:", result["iterations"])
    rounded_probs = []
    for k in range(len(result["final_probabilities"])):
        rounded_probs.append(round(result["final_probabilities"][k], 3))
    print("Final alpha probs   :", rounded_probs)
    print("Run time (s)        :", round(result["run_time"], 2))
    if not os.path.isdir("results"):
        os.mkdir("results")               # create the results folder if it is missing
    save_history_csv(result["history"], "results/grasp_iterations.csv")
    print("Iteration table saved to results/grasp_iterations.csv")
