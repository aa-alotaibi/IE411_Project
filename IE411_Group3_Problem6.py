# =====================================================================
# IE 411 Operations Research II - Course Team Project
# Group 3 - Problem 6
#
# Locating waste transfer stations:
# Single-Source Capacitated Facility Location Problem (SSCFLP)
#
# Methods: Genetic Algorithm (GA)
#          Reactive GRASP (reference paper: Delmaire, Diaz, Fernandez & Ortega, 1999)
#          Exact MIP model solved with the HiGHS solver (time limit 1 hour)
#
# Input : CFLP_Data.xlsx  (part "Problem 6:" of the sheets Sites, Customers, Distances)
# Output: folder "results" (CSV tables and PNG figures)
#
# Libraries used: openpyxl (reading Excel), random (random numbers),
#                 matplotlib (graphs), highspy (solver).
#                 os, time and csv are part of standard Python.
#
# Sections:
#   1. Reading the data and the cost function
#   2. Genetic Algorithm
#   3. Reactive GRASP
#   4. Exact MIP model (HiGHS)
#   5. Graphs: location-allocation map and convergence plot
#   6. 20 runs of each heuristic, summary and gap
#   7. Parameter experiments (about -50% and +50%)
#   8. Main program
# =====================================================================

import os
import time
import csv
import random
import openpyxl
import highspy
import matplotlib
matplotlib.use("Agg")                  # save the figures to files without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

# ----------------------- What to run (True / False) -----------------------
RUN_SOLVER = True        # exact MIP model with HiGHS (time limit 1 hour)
RUN_BASELINE = True      # seed-1 run of each heuristic (iteration tables, maps, convergence)
                         # + the 20 runs of each heuristic with the given parameters
RUN_SENSITIVITY = True   # parameter experiments: 8 extra settings x 20 runs
                         # (the given setting is taken from the 20 runs above when available)


# =====================================================================
# SECTION 1: READING THE DATA AND THE COST FUNCTION
# =====================================================================

FILE_NAME = "CFLP_Data.xlsx"
PROBLEM_LABEL = "Problem 6:"
UNIT_TRANSPORT_COST = 40      # dollars per tonne per km (from the problem statement)


# ---------------------------------------------------------------------
# Find the row where a label such as "Problem 6:" is written in column A
# ---------------------------------------------------------------------
def find_problem_row(sheet, label):
    row = 1
    while row <= sheet.max_row:
        value = sheet.cell(row=row, column=1).value
        if value is not None and str(value).strip() == label:
            return row
        row = row + 1
    return -1


# ---------------------------------------------------------------------
# Read all the data of Problem 6 from the three sheets
# ---------------------------------------------------------------------
def read_data(file_name):
    workbook = openpyxl.load_workbook(file_name, data_only=True)

    # ---------- Sheet "Sites": x, y, fixed cost, capacity ----------
    sheet = workbook["Sites"]
    start = find_problem_row(sheet, PROBLEM_LABEL)
    if start == -1:
        raise ValueError(PROBLEM_LABEL + " not found in sheet " + sheet.title)
    site_x = []
    site_y = []
    fixed_cost = []
    capacity = []
    row = start + 2                     # skip the label row and the header row
    while row <= sheet.max_row and sheet.cell(row=row, column=1).value is not None:
        site_x.append(float(sheet.cell(row=row, column=2).value))
        site_y.append(float(sheet.cell(row=row, column=3).value))
        fixed_cost.append(float(sheet.cell(row=row, column=4).value))
        capacity.append(float(sheet.cell(row=row, column=5).value))
        row = row + 1
    num_sites = len(fixed_cost)

    # ---------- Sheet "Customers": x, y, demand of every district ----------
    sheet = workbook["Customers"]
    start = find_problem_row(sheet, PROBLEM_LABEL)
    if start == -1:
        raise ValueError(PROBLEM_LABEL + " not found in sheet " + sheet.title)
    zone_x = []
    zone_y = []
    demand = []
    row = start + 2
    while row <= sheet.max_row and sheet.cell(row=row, column=1).value is not None:
        zone_x.append(float(sheet.cell(row=row, column=2).value))
        zone_y.append(float(sheet.cell(row=row, column=3).value))
        demand.append(float(sheet.cell(row=row, column=4).value))
        row = row + 1
    num_zones = len(demand)

    # ---------- Sheet "Distances": distance[site][zone] in km ----------
    sheet = workbook["Distances"]
    start = find_problem_row(sheet, PROBLEM_LABEL)
    if start == -1:
        raise ValueError(PROBLEM_LABEL + " not found in sheet " + sheet.title)
    distance = []
    for i in range(num_sites):
        row = start + 2 + i             # one row per site (S1, S2, ...)
        distances_of_site = []
        for j in range(num_zones):
            column = 2 + j              # column B is zone Z1
            distances_of_site.append(float(sheet.cell(row=row, column=column).value))
        distance.append(distances_of_site)

    data = {
        "num_sites": num_sites,
        "num_zones": num_zones,
        "site_x": site_x,
        "site_y": site_y,
        "fixed_cost": fixed_cost,
        "capacity": capacity,
        "zone_x": zone_x,
        "zone_y": zone_y,
        "demand": demand,
        "distance": distance,
    }
    return data


# ---------------------------------------------------------------------
# Transportation cost of sending district j to site i
#   = unit cost x distance x demand
# ---------------------------------------------------------------------
def transport_cost(data, i, j):
    return UNIT_TRANSPORT_COST * data["distance"][i][j] * data["demand"][j]


# ---------------------------------------------------------------------
# Total cost of a solution
#   assignment[j] = the site (0, 1, ..., num_sites-1) that serves district j
#   total cost = fixed cost of every open site + all transportation costs
#   A site is open if at least one district is assigned to it.
# ---------------------------------------------------------------------
def total_cost(data, assignment):
    is_open = []
    for i in range(data["num_sites"]):
        is_open.append(False)

    transport = 0.0
    for j in range(data["num_zones"]):
        i = assignment[j]
        if i < 0:
            raise ValueError("District " + str(j + 1) + " is not assigned to any site")
        is_open[i] = True
        transport = transport + transport_cost(data, i, j)

    fixed = 0.0
    for i in range(data["num_sites"]):
        if is_open[i]:
            fixed = fixed + data["fixed_cost"][i]

    return fixed + transport


# ---------------------------------------------------------------------
# Total load (tonnes/day) assigned to every site
# ---------------------------------------------------------------------
def site_loads(data, assignment):
    load = []
    for i in range(data["num_sites"]):
        load.append(0.0)
    for j in range(data["num_zones"]):
        i = assignment[j]
        if i < 0:
            raise ValueError("District " + str(j + 1) + " is not assigned to any site")
        load[i] = load[i] + data["demand"][j]
    return load


# ---------------------------------------------------------------------
# Total capacity excess over all sites (0 means the solution is feasible)
# ---------------------------------------------------------------------
def capacity_excess(data, assignment):
    load = site_loads(data, assignment)
    excess = 0.0
    for i in range(data["num_sites"]):
        if load[i] > data["capacity"][i]:
            excess = excess + (load[i] - data["capacity"][i])
    return excess


# ---------------------------------------------------------------------
# Quick test: runs only when this file is run directly
# ---------------------------------------------------------------------


# =====================================================================
# SECTION 2: GENETIC ALGORITHM (GA)
# =====================================================================

POPULATION_SIZE = 60
NUM_GENERATIONS = 300
CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.04          # probability of flipping each gene
OPEN_PROBABILITY = 0.4        # initial population: each site opened with prob. 0.4
NUM_ELITES = 2                # best chromosomes copied unchanged
GA_PENALTY = 1000000             # 10^6 for every district that cannot be assigned


# ---------------------------------------------------------------------
# Order of the districts by decreasing demand (computed once).
# Simple selection sort; ties keep the smaller district number first.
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


# ---------------------------------------------------------------------
# Evaluate a chromosome (table: "Evaluating a solution")
#   1. Pay the fixed cost of every opened site.
#   2. Take the districts in decreasing order of demand; assign each one
#      to the cheapest open site that still has enough capacity.
#   3. If a district cannot be assigned, add a penalty of 10^6.
# Returns: total cost, assignment list (-1 = not assigned), number of unassigned
# ---------------------------------------------------------------------
def evaluate_chromosome(data, order, chromosome):
    num_sites = data["num_sites"]
    num_zones = data["num_zones"]

    cost = 0.0
    remaining = []
    for i in range(num_sites):
        remaining.append(data["capacity"][i])
        if chromosome[i] == 1:
            cost = cost + data["fixed_cost"][i]

    assignment = []
    for j in range(num_zones):
        assignment.append(-1)

    unassigned = 0
    for k in range(num_zones):
        j = order[k]
        best_site = -1
        best_cost = 0.0
        for i in range(num_sites):
            if chromosome[i] == 1 and remaining[i] >= data["demand"][j]:
                c = transport_cost(data, i, j)
                if best_site == -1 or c < best_cost:
                    best_site = i
                    best_cost = c
        if best_site == -1:
            unassigned = unassigned + 1
            cost = cost + GA_PENALTY
        else:
            assignment[j] = best_site
            remaining[best_site] = remaining[best_site] - data["demand"][j]
            cost = cost + best_cost

    return cost, assignment, unassigned


# ---------------------------------------------------------------------
# Initial population: random 0/1 strings, each site opened with prob. 0.4
# ---------------------------------------------------------------------
def initial_population(num_sites, size):
    population = []
    for p in range(size):
        chromosome = []
        for i in range(num_sites):
            if random.random() < OPEN_PROBABILITY:
                chromosome.append(1)
            else:
                chromosome.append(0)
        population.append(chromosome)
    return population


# ---------------------------------------------------------------------
# Parent selection by cumulative fitness % (roulette wheel)
#   fitness = 1 / total cost ; one random number r in [0, 1)
#   the parent is the first chromosome whose cumulative % reaches r
# ---------------------------------------------------------------------
def select_parent(cumulative):
    r = random.random()
    for p in range(len(cumulative)):
        if r <= cumulative[p]:
            return p
    return len(cumulative) - 1


# ---------------------------------------------------------------------
# Two-point crossover: choose two cut points and exchange the middle parts
# ---------------------------------------------------------------------
def two_point_crossover(parent1, parent2):
    n = len(parent1)
    cut1 = random.randint(1, n - 1)
    cut2 = random.randint(1, n - 1)
    while cut2 == cut1:
        cut2 = random.randint(1, n - 1)
    if cut1 > cut2:
        temp = cut1
        cut1 = cut2
        cut2 = temp

    child1 = []
    child2 = []
    for i in range(n):
        if i >= cut1 and i < cut2:          # middle part: exchanged
            child1.append(parent2[i])
            child2.append(parent1[i])
        else:                               # outer parts: kept
            child1.append(parent1[i])
            child2.append(parent2[i])
    return child1, child2


# ---------------------------------------------------------------------
# Mutation: flip every gene with probability 0.04 (open <-> close)
# ---------------------------------------------------------------------
def mutate(chromosome, mutation_rate):
    for i in range(len(chromosome)):
        if random.random() < mutation_rate:
            chromosome[i] = 1 - chromosome[i]
    return chromosome


def copy_list(values):
    new_list = []
    for v in values:
        new_list.append(v)
    return new_list


# ---------------------------------------------------------------------
# Main GA loop
# Returns the best solution and the table of all generations
# ---------------------------------------------------------------------
def run_ga(data, population_size=POPULATION_SIZE, num_generations=NUM_GENERATIONS,
           crossover_rate=CROSSOVER_RATE, mutation_rate=MUTATION_RATE, seed=None, show=True):
    if seed is not None:
        random.seed(seed)
    start_time = time.time()
    order = zones_by_decreasing_demand(data)

    population = initial_population(data["num_sites"], population_size)

    best_chromosome = None
    best_cost = -1.0
    best_assignment = None
    history = []                        # one row per generation (the iteration table)

    for generation in range(num_generations + 1):
        # ----- evaluate the whole population -----
        costs = []
        for p in range(population_size):
            cost, assignment, unassigned = evaluate_chromosome(data, order, population[p])
            costs.append(cost)

        # ----- best of this generation -----
        gen_best = 0
        for p in range(1, population_size):
            if costs[p] < costs[gen_best]:
                gen_best = p

        new_best = False
        if best_cost < 0 or costs[gen_best] < best_cost:
            best_cost = costs[gen_best]
            best_chromosome = copy_list(population[gen_best])
            new_best = True

        open_sites = []
        for i in range(data["num_sites"]):
            if population[gen_best][i] == 1:
                open_sites.append(i + 1)
        total = 0.0
        for p in range(population_size):
            total = total + costs[p]
        new_best_text = ""
        if new_best:
            new_best_text = "YES"
        history.append({
            "generation": generation,
            "gen_best_cost": round(costs[gen_best], 2),
            "gen_average_cost": round(total / population_size, 2),
            "best_so_far": round(best_cost, 2),
            "open_sites_of_gen_best": str(open_sites),
            "new_best": new_best_text,
        })
        if show and new_best:
            print("Generation", generation, "-> new best cost", round(best_cost, 2),
                  "| open sites", open_sites)

        if generation == num_generations:
            break

        # ----- cumulative fitness % (fitness = 1 / cost) -----
        fitness = []
        sum_fitness = 0.0
        for p in range(population_size):
            fitness.append(1.0 / costs[p])
            sum_fitness = sum_fitness + fitness[p]
        cumulative = []
        running = 0.0
        for p in range(population_size):
            running = running + fitness[p] / sum_fitness
            cumulative.append(running)

        # ----- elitism: copy the 2 best chromosomes unchanged -----
        new_population = []
        used = []
        for e in range(NUM_ELITES):
            best_p = -1
            for p in range(population_size):
                already_used = False
                for u in used:
                    if u == p:
                        already_used = True
                if not already_used and (best_p == -1 or costs[p] < costs[best_p]):
                    best_p = p
            used.append(best_p)
            new_population.append(copy_list(population[best_p]))

        # ----- selection + crossover + mutation -----
        while len(new_population) < population_size:
            parent1 = population[select_parent(cumulative)]
            parent2 = population[select_parent(cumulative)]
            if random.random() < crossover_rate:
                child1, child2 = two_point_crossover(parent1, parent2)
            else:
                child1 = copy_list(parent1)
                child2 = copy_list(parent2)
            new_population.append(mutate(child1, mutation_rate))
            if len(new_population) < population_size:
                new_population.append(mutate(child2, mutation_rate))

        population = new_population

    best_cost, best_assignment, unassigned = evaluate_chromosome(data, order, best_chromosome)
    run_time = time.time() - start_time
    return {
        "best_chromosome": best_chromosome,
        "best_cost": best_cost,
        "best_assignment": best_assignment,
        "unassigned": unassigned,
        "history": history,
        "run_time": run_time,
    }


# ---------------------------------------------------------------------
# Save the iteration table to a CSV file
# ---------------------------------------------------------------------
def save_ga_history_csv(history, file_name):
    columns = ["generation", "gen_best_cost", "gen_average_cost",
               "best_so_far", "open_sites_of_gen_best", "new_best"]
    with open(file_name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in history:
            writer.writerow(row)


# ---------------------------------------------------------------------
# Quick test: one GA run
# ---------------------------------------------------------------------


# =====================================================================
# SECTION 3: REACTIVE GRASP
# =====================================================================

ALPHA_VALUES = [0.05, 0.15, 0.25, 0.35]   # candidate values of the RCL parameter
UPDATE_EVERY = 25                         # update alpha probabilities every 25 iterations
POWER = 8                                 # q_k = (f* / A_k) ^ 8
MAX_ITERATIONS = 150                      # GRASP iterations
NO_IMPROVE_LIMIT = 50                     # stop after 50 iterations without improvement
GRASP_PENALTY = 1000000                         # 10^6 x (excess capacity)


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
            cost = cost + GRASP_PENALTY * (load[i] - data["capacity"][i])
    return cost, load, count


# ---------------------------------------------------------------------
# Penalty of one site for a given load: 10^6 x (load - capacity) if the
# load is above the capacity, otherwise 0.
# Used by the local search moves so that every delta is the change of the
# full cost (fixed + transport + penalty).
# ---------------------------------------------------------------------
def site_penalty(data, i, site_load):
    if site_load > data["capacity"][i]:
        return GRASP_PENALTY * (site_load - data["capacity"][i])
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


def save_grasp_history_csv(history, file_name):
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


# =====================================================================
# SECTION 4: EXACT MIP MODEL SOLVED WITH HiGHS (TIME LIMIT 1 HOUR)
# =====================================================================

TIME_LIMIT = 3600.0            # seconds (1 hour, as required)


# ---------------------------------------------------------------------
# Column number of each variable inside the solver
#   y[i]    -> column i
#   x[i][j] -> column num_sites + i * num_zones + j
# ---------------------------------------------------------------------
def y_column(data, i):
    return i


def x_column(data, i, j):
    return data["num_sites"] + i * data["num_zones"] + j


# ---------------------------------------------------------------------
# Build the model, solve it, and return the results
# ---------------------------------------------------------------------
def solve_mip(data, time_limit, show):
    num_sites = data["num_sites"]
    num_zones = data["num_zones"]
    infinity = highspy.kHighsInf

    model = highspy.Highs()
    model.setOptionValue("output_flag", show)
    model.setOptionValue("time_limit", time_limit)

    # ---------- Variables (all binary) and their cost ----------
    for i in range(num_sites):
        model.addVar(0.0, 1.0)
        model.changeColCost(y_column(data, i), data["fixed_cost"][i])
        model.changeColIntegrality(y_column(data, i), highspy.HighsVarType.kInteger)
    for i in range(num_sites):
        for j in range(num_zones):
            model.addVar(0.0, 1.0)
            model.changeColCost(x_column(data, i, j), transport_cost(data, i, j))
            model.changeColIntegrality(x_column(data, i, j), highspy.HighsVarType.kInteger)

    # ---------- Every district is served by exactly one site ----------
    for j in range(num_zones):
        columns = []
        values = []
        for i in range(num_sites):
            columns.append(x_column(data, i, j))
            values.append(1.0)
        model.addRow(1.0, 1.0, len(columns), columns, values)

    # ---------- Capacity: sum_j h[j] x[i][j] - C[i] y[i] <= 0 ----------
    for i in range(num_sites):
        columns = []
        values = []
        for j in range(num_zones):
            columns.append(x_column(data, i, j))
            values.append(data["demand"][j])
        columns.append(y_column(data, i))
        values.append(-data["capacity"][i])
        model.addRow(-infinity, 0.0, len(columns), columns, values)

    # ---------- Linking: x[i][j] - y[i] <= 0 ----------
    for i in range(num_sites):
        for j in range(num_zones):
            columns = [x_column(data, i, j), y_column(data, i)]
            values = [1.0, -1.0]
            model.addRow(-infinity, 0.0, 2, columns, values)

    # ---------- Solve ----------
    start = time.time()
    model.run()
    run_time = time.time() - start

    status = model.modelStatusToString(model.getModelStatus())
    info = model.getInfo()

    # If the time limit ends before any feasible solution is found,
    # there is no solution to read (primal solution status 2 = feasible).
    if info.primal_solution_status != 2:
        result = {
            "status": status,
            "best_cost": None,
            "lower_bound": info.mip_dual_bound,
            "gap_percent": None,
            "open_sites": [],
            "assignment": None,
            "run_time": run_time,
        }
        return result

    solution = model.getSolution().col_value

    # Read the solution: open sites and the site of every district
    open_sites = []
    for i in range(num_sites):
        if solution[y_column(data, i)] > 0.5:
            open_sites.append(i + 1)          # site numbers start from 1
    assignment = []
    for j in range(num_zones):
        chosen = -1
        for i in range(num_sites):
            if solution[x_column(data, i, j)] > 0.5:
                chosen = i
        assignment.append(chosen)

    result = {
        "status": status,
        "best_cost": info.objective_function_value,
        "lower_bound": info.mip_dual_bound,
        "gap_percent": info.mip_gap * 100.0,
        "open_sites": open_sites,
        "assignment": assignment,
        "run_time": run_time,
    }
    return result


# ---------------------------------------------------------------------
# Save the solver results to a small CSV file
# ---------------------------------------------------------------------
def save_solver_csv(result, file_name):
    file = open(file_name, "w")
    file.write("status,best_cost,lower_bound,gap_percent,run_time_s,open_sites\n")
    file.write(result["status"] + "," + str(round(result["best_cost"], 2)) + ","
               + str(round(result["lower_bound"], 2)) + "," + str(round(result["gap_percent"], 4)) + ","
               + str(round(result["run_time"], 2)) + ",\"" + str(result["open_sites"]) + "\"\n")
    file.close()


# ---------------------------------------------------------------------
# Run only when this file is run directly
# ---------------------------------------------------------------------


# =====================================================================
# SECTION 5: GRAPHS: LOCATION-ALLOCATION MAP AND CONVERGENCE PLOT
# =====================================================================

OPEN_SITE_COLOR = "red"
DISTRICT_COLOR = "blue"
LINE_COLOR = "lightgray"
CLOSED_SITE_COLOR = "gray"
TEXT_COLOR = "black"
BEST_LINE_COLOR = "blue"


# ---------------------------------------------------------------------
# Location-allocation map
#   assignment[j] = site (0 ... num_sites-1) that serves district j
#                   (-1 if the district is not assigned)
#   is_open[i]    = True if site i is open in the solution
#                   (GA: gene = 1 in the chromosome; GRASP: at least one district)
# ---------------------------------------------------------------------
def plot_map(data, assignment, is_open, title, file_name):
    num_sites = data["num_sites"]
    num_zones = data["num_zones"]

    # load of every site (unassigned districts are skipped)
    load = []
    for i in range(num_sites):
        load.append(0.0)
    for j in range(num_zones):
        if assignment[j] >= 0:
            load[assignment[j]] = load[assignment[j]] + data["demand"][j]

    figure, axis = plt.subplots(figsize=(9, 7.5))

    # 1) a thin line from every district to the site that serves it
    for j in range(num_zones):
        i = assignment[j]
        if i < 0:
            continue
        axis.plot([data["zone_x"][j], data["site_x"][i]],
                  [data["zone_y"][j], data["site_y"][i]],
                  color=LINE_COLOR, linewidth=0.8, zorder=1)

    # 2) the districts
    axis.scatter(data["zone_x"], data["zone_y"], s=22, color=DISTRICT_COLOR,
                 zorder=2, label="District (customer zone)")

    # 3) the sites: closed ones as empty grey squares, open ones as red squares
    closed_x = []
    closed_y = []
    open_x = []
    open_y = []
    for i in range(num_sites):
        if is_open[i]:
            open_x.append(data["site_x"][i])
            open_y.append(data["site_y"][i])
        else:
            closed_x.append(data["site_x"][i])
            closed_y.append(data["site_y"][i])
    axis.scatter(closed_x, closed_y, s=70, marker="s", facecolor="white",
                 edgecolor=CLOSED_SITE_COLOR, linewidth=1.2, zorder=3, label="Closed site")
    axis.scatter(open_x, open_y, s=120, marker="s", color=OPEN_SITE_COLOR,
                 zorder=4, label="Open transfer station")

    # 4) labels: site number for every site, load / capacity for the open ones
    for i in range(num_sites):
        if is_open[i]:
            text = "S" + str(i + 1) + "  (" + str(int(load[i])) + "/" + str(int(data["capacity"][i])) + " t)"
            axis.annotate(text, (data["site_x"][i], data["site_y"][i]), xytext=(8, 6),
                          textcoords="offset points", fontsize=9, color=TEXT_COLOR, zorder=5)
        else:
            axis.annotate("S" + str(i + 1), (data["site_x"][i], data["site_y"][i]), xytext=(6, -10),
                          textcoords="offset points", fontsize=7.5, color=CLOSED_SITE_COLOR, zorder=5)

    axis.set_title(title)
    axis.set_xlabel("x coordinate (km)")
    axis.set_ylabel("y coordinate (km)")
    axis.set_aspect("equal")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3)
    figure.tight_layout()
    figure.savefig(file_name, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------
# Convergence plot: best objective value so far versus iteration number
#   iterations     = x values (iteration or generation numbers)
#   best_values    = best cost found up to each iteration
#   current_values = cost found in each iteration (shown as light dots);
#                    an empty list means: draw the best line only
# ---------------------------------------------------------------------
def plot_convergence(iterations, best_values, current_values, x_label, current_label,
                     title, file_name):
    figure, axis = plt.subplots(figsize=(9, 5))

    if len(current_values) > 0:
        axis.scatter(iterations, current_values, s=9, color=CLOSED_SITE_COLOR,
                     zorder=1, label=current_label)
    axis.plot(iterations, best_values, color=BEST_LINE_COLOR, linewidth=2,
              drawstyle="steps-post", zorder=2, label="Best objective value so far")

    # mark the iteration where the final best value was first reached
    last = len(best_values) - 1
    first_index = last
    while first_index > 0 and best_values[first_index - 1] == best_values[last]:
        first_index = first_index - 1
    axis.scatter([iterations[first_index]], [best_values[last]], s=40,
                 color=BEST_LINE_COLOR, zorder=3)
    axis.annotate("{:,.1f}".format(best_values[last]) + "  (" + x_label.lower() + " "
                  + str(iterations[first_index]) + ")",
                  (iterations[first_index], best_values[last]), xytext=(0, 10),
                  textcoords="offset points", fontsize=9, color=TEXT_COLOR, ha="center")

    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Total cost ($)")
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(True, alpha=0.3)
    if len(current_values) > 0:
        axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(file_name, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------
# Convergence plot from the history list of the GA (one row per generation)
# With elitism the best chromosome of every generation is the best found so
# far, so the GA plot shows the best line only.
# ---------------------------------------------------------------------
def plot_ga_convergence(history, title, file_name):
    iterations = []
    best_values = []
    for row in history:
        iterations.append(row["generation"])
        best_values.append(row["best_so_far"])
    plot_convergence(iterations, best_values, [], "Generation", "", title, file_name)


# ---------------------------------------------------------------------
# Convergence plot from the history list of the GRASP (one row per iteration)
# ---------------------------------------------------------------------
def plot_grasp_convergence(history, title, file_name):
    iterations = []
    best_values = []
    current_values = []
    for row in history:
        iterations.append(row["iteration"])
        best_values.append(row["best_so_far"])
        current_values.append(row["after_local_search"])
    plot_convergence(iterations, best_values, current_values, "Iteration",
                     "Cost of the iteration (after local search)", title, file_name)


# ---------------------------------------------------------------------
# Run one GA and one GRASP (seed 1, the same runs as the iteration tables)
# and draw their maps and convergence plots
# ---------------------------------------------------------------------


# =====================================================================
# SECTION 6: 20 RUNS OF EACH HEURISTIC, SUMMARY AND GAP
# =====================================================================

NUM_RUNS = 20


# ---------------------------------------------------------------------
# Generation / iteration in which the final best value was first found
# ---------------------------------------------------------------------
def first_time_best_found(history, counter_name):
    last = len(history) - 1
    k = last
    while k > 0 and history[k - 1]["best_so_far"] == history[last]["best_so_far"]:
        k = k - 1
    return history[k][counter_name]


# ---------------------------------------------------------------------
# Run the GA num_runs times (seed = run number) and keep one row per run.
# population_size and mutation_rate are given so that the same function is
# used for the 20 runs and for the parameter experiments.
# ---------------------------------------------------------------------
def run_ga_many(data, num_runs, population_size, mutation_rate, show_runs):
    rows = []
    for run in range(1, num_runs + 1):
        result = run_ga(data, population_size=population_size, mutation_rate=mutation_rate,
                        seed=run, show=False)
        open_sites = []
        for i in range(data["num_sites"]):
            if result["best_chromosome"][i] == 1:
                open_sites.append(i + 1)
        # feasible = every district assigned and no site above its capacity
        feasible = False
        if result["unassigned"] == 0:
            if capacity_excess(data, result["best_assignment"]) == 0:
                feasible = True
        curve = []                               # best value so far of every generation
        for row in result["history"]:
            curve.append(row["best_so_far"])
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "generation"),
            "open_sites": open_sites,
            "curve": curve,
        })
        if show_runs:
            print("  GA    run", run, ": cost", round(result["best_cost"], 2),
                  "| time", round(result["run_time"], 2), "s")
    return rows


# ---------------------------------------------------------------------
# Run the Reactive GRASP num_runs times (seed = run number)
# ---------------------------------------------------------------------
def run_grasp_many(data, num_runs, update_every, power, show_runs):
    rows = []
    for run in range(1, num_runs + 1):
        result = run_grasp(data, update_every=update_every, power=power, seed=run, show=False)
        # feasible = no site above its capacity
        feasible = False
        if capacity_excess(data, result["best_assignment"]) == 0:
            feasible = True
        curve = []                               # best value so far of every iteration
        for row in result["history"]:
            curve.append(row["best_so_far"])
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "iteration"),
            "open_sites": result["open_sites"],
            "curve": curve,
        })
        if show_runs:
            print("  GRASP run", run, ": cost", round(result["best_cost"], 2),
                  "| time", round(result["run_time"], 2), "s")
    return rows


# ---------------------------------------------------------------------
# Summary of the runs: best, average, worst, standard deviation, average time
# Standard deviation = sample standard deviation (divide by n - 1),
# the same as STDEV / STDEV.S in Excel.
# ---------------------------------------------------------------------
def summarize(rows, reference_value):
    n = len(rows)
    best = rows[0]["best_cost"]
    worst = rows[0]["best_cost"]
    total = 0.0
    total_time = 0.0
    for k in range(n):
        cost = rows[k]["best_cost"]
        if cost < best:
            best = cost
        if cost > worst:
            worst = cost
        total = total + cost
        total_time = total_time + rows[k]["run_time"]
    average = total / n

    squares = 0.0
    for k in range(n):
        squares = squares + (rows[k]["best_cost"] - average) ** 2
    std = (squares / (n - 1)) ** 0.5

    times_reference = 0
    for k in range(n):
        if abs(rows[k]["best_cost"] - reference_value) < 0.01:
            times_reference = times_reference + 1

    feasible_runs = 0
    for k in range(n):
        if rows[k]["feasible"]:
            feasible_runs = feasible_runs + 1

    summary = {
        "feasible_runs": feasible_runs,
        "best": best,
        "average": average,
        "worst": worst,
        "std": std,
        "average_time": total_time / n,
        "gap_best": 100.0 * (best - reference_value) / reference_value,
        "gap_average": 100.0 * (average - reference_value) / reference_value,
        "gap_worst": 100.0 * (worst - reference_value) / reference_value,
        "times_reference": times_reference,
    }
    return summary


# ---------------------------------------------------------------------
# Save the 20 runs of one method to a CSV file
# ---------------------------------------------------------------------
def save_runs_csv(rows, counter_name, reference_value, file_name):
    file = open(file_name, "w")
    file.write("run,seed,best_cost,gap_percent,run_time_s,feasible," + counter_name + "_best_found,open_sites\n")
    for k in range(len(rows)):
        row = rows[k]
        gap = 100.0 * (row["best_cost"] - reference_value) / reference_value
        file.write(str(row["run"]) + "," + str(row["run"]) + ","
                   + str(round(row["best_cost"], 2)) + "," + str(round(gap, 4)) + ","
                   + str(round(row["run_time"], 3)) + "," + str(row["feasible"]) + ","
                   + str(row["found_at"]) + ",\""
                   + str(row["open_sites"]) + "\"\n")
    file.close()


# ---------------------------------------------------------------------
# Save the summary of both methods to one CSV file
# ---------------------------------------------------------------------
def save_summary_csv(names, summaries, reference_value, reference_source, file_name):
    file = open(file_name, "w")
    file.write("method,best,average,worst,std_dev,average_time_s,gap_best_percent,"
               + "gap_average_percent,gap_worst_percent,runs_reaching_reference,feasible_runs,"
               + "number_of_runs,reference_value,reference_source\n")
    for k in range(len(names)):
        s = summaries[k]
        file.write(names[k] + "," + str(round(s["best"], 2)) + "," + str(round(s["average"], 2)) + ","
                   + str(round(s["worst"], 2)) + "," + str(round(s["std"], 2)) + ","
                   + str(round(s["average_time"], 3)) + "," + str(round(s["gap_best"], 4)) + ","
                   + str(round(s["gap_average"], 4)) + "," + str(round(s["gap_worst"], 4)) + ","
                   + str(s["times_reference"]) + "," + str(s["feasible_runs"]) + "," + str(NUM_RUNS) + ","
                   + str(round(reference_value, 2)) + "," + reference_source + "\n")
    file.close()


def print_summary(name, s):
    print(name)
    print("  Best              :", round(s["best"], 2))
    print("  Average           :", round(s["average"], 2))
    print("  Worst             :", round(s["worst"], 2))
    print("  Std. deviation    :", round(s["std"], 2))
    print("  Average time (s)  :", round(s["average_time"], 2))
    print("  Gap best / avg / worst (%) :", round(s["gap_best"], 3), "/",
          round(s["gap_average"], 3), "/", round(s["gap_worst"], 3))
    print("  Runs reaching the reference:", s["times_reference"], "/", NUM_RUNS)
    print("  Feasible runs              :", s["feasible_runs"], "/", NUM_RUNS)


# ---------------------------------------------------------------------
# Main: reference value, 20 runs of each heuristic, summary and gap
# ---------------------------------------------------------------------


# =====================================================================
# SECTION 7: PARAMETER EXPERIMENTS (ABOUT -50% AND +50%)
# =====================================================================

OUTPUT_FOLDER = "results/sensitivity"


# ---------------------------------------------------------------------
# Average convergence curve of the 20 runs.
# GRASP runs can stop early (50 iterations without improvement); after a run
# stops, its last best value is kept until the longest run ends.
# ---------------------------------------------------------------------
def average_curve(rows):
    length = 0
    for k in range(len(rows)):
        if len(rows[k]["curve"]) > length:
            length = len(rows[k]["curve"])
    average = []
    for t in range(length):
        total = 0.0
        for k in range(len(rows)):
            curve = rows[k]["curve"]
            if t < len(curve):
                total = total + curve[t]
            else:
                total = total + curve[len(curve) - 1]
        average.append(total / len(rows))
    return average


def x_values(first, length):
    values = []
    for t in range(length):
        values.append(first + t)
    return values


# ---------------------------------------------------------------------
# One figure per parameter: the average convergence of low / given / high
# ---------------------------------------------------------------------
def plot_comparison(curves, labels, first_x, x_label, title, file_name):
    colors = ["green", "blue", "red"]
    figure, axis = plt.subplots(figsize=(9, 5))
    for k in range(len(curves)):
        axis.plot(x_values(first_x, len(curves[k])), curves[k], color=colors[k],
                  linewidth=1.8, label=labels[k])
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Average best total cost of 20 runs ($)")
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(file_name, dpi=200)
    plt.close(figure)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# The settings of the parameter experiments (one parameter changed at a time)
# each setting: [method, parameter, level, value text, values used]
#   GA values    = [population size, mutation rate]
#   GRASP values = [alpha update period, power]
# ---------------------------------------------------------------------
def sensitivity_settings():
    settings = [
        ["GA", "Population size", "given", str(POPULATION_SIZE), [POPULATION_SIZE, MUTATION_RATE]],
        ["GA", "Population size", "low (-50%)", "30", [30, MUTATION_RATE]],
        ["GA", "Population size", "high (+50%)", "90", [90, MUTATION_RATE]],
        ["GA", "Mutation rate", "low (-50%)", "0.02", [POPULATION_SIZE, 0.02]],
        ["GA", "Mutation rate", "high (+50%)", "0.06", [POPULATION_SIZE, 0.06]],
        ["GRASP", "Alpha update period", "given", str(UPDATE_EVERY), [UPDATE_EVERY, POWER]],
        ["GRASP", "Alpha update period", "low (-50%)", "13", [13, POWER]],
        ["GRASP", "Alpha update period", "high (+50%)", "38", [38, POWER]],
        ["GRASP", "Power", "low (-50%)", "4", [UPDATE_EVERY, 4]],
        ["GRASP", "Power", "high (+50%)", "12", [UPDATE_EVERY, 12]],
    ]
    return settings


# ---------------------------------------------------------------------
# Summary table, table of all runs, convergence plots and comparison plots
# of the parameter experiments
# ---------------------------------------------------------------------
def save_sensitivity_outputs(settings, all_rows, reference_value, reference_source):
    if not os.path.isdir(OUTPUT_FOLDER):
        os.mkdir(OUTPUT_FOLDER)

    # ---------- summary table (one row per setting; the given setting is shown
    #            under both parameters of its method) ----------
    table_order = [[0, 1, 2], [0, 3, 4], [5, 6, 7], [5, 8, 9]]
    parameter_names = ["Population size", "Mutation rate", "Alpha update period", "Power"]
    given_values = [str(POPULATION_SIZE), str(MUTATION_RATE), str(UPDATE_EVERY), str(POWER)]
    file = open(OUTPUT_FOLDER + "/sensitivity_summary.csv", "w")
    file.write("method,parameter,level,value,best,average,worst,std_dev,average_time_s,"
               + "gap_best_percent,gap_average_percent,runs_reaching_reference,feasible_runs\n")
    print()
    print("Reference value:", round(reference_value, 2), "-", reference_source)
    print()
    print("Method | Parameter | Level | Value | Best | Average | Worst | Std | Avg time (s) | Gap best % | Gap avg %")
    for p in range(len(table_order)):
        for q in range(3):
            s = table_order[p][q]
            summary = summarize(all_rows[s], reference_value)
            value = settings[s][3]
            if settings[s][2] == "given":
                value = given_values[p]         # the given value of THIS parameter
            line = (settings[s][0] + "," + parameter_names[p] + "," + settings[s][2] + ",\""
                    + value + "\"," + str(round(summary["best"], 2)) + ","
                    + str(round(summary["average"], 2)) + "," + str(round(summary["worst"], 2)) + ","
                    + str(round(summary["std"], 2)) + "," + str(round(summary["average_time"], 3)) + ","
                    + str(round(summary["gap_best"], 4)) + "," + str(round(summary["gap_average"], 4)) + ","
                    + str(summary["times_reference"]) + "," + str(summary["feasible_runs"]) + "\n")
            file.write(line)
            print(settings[s][0], "|", parameter_names[p], "|", settings[s][2], "|", value, "|",
                  round(summary["best"], 1), "|", round(summary["average"], 1), "|",
                  round(summary["worst"], 1), "|", round(summary["std"], 1), "|",
                  round(summary["average_time"], 2), "|", round(summary["gap_best"], 3), "|",
                  round(summary["gap_average"], 3))
    file.close()

    # ---------- every run of every setting ----------
    file = open(OUTPUT_FOLDER + "/sensitivity_all_runs.csv", "w")
    file.write("method,parameter_changed,level,value,run,seed,best_cost,run_time_s,feasible,best_found_at\n")
    for s in range(len(settings)):
        parameter = settings[s][1]
        value = settings[s][3]
        if settings[s][2] == "given":
            parameter = "none (given values)"
            value = "all given values"
        for k in range(len(all_rows[s])):
            row = all_rows[s][k]
            file.write(settings[s][0] + "," + parameter + "," + settings[s][2] + ",\"" + value
                       + "\"," + str(row["run"]) + "," + str(row["run"]) + ","
                       + str(round(row["best_cost"], 2)) + "," + str(round(row["run_time"], 3)) + ","
                       + str(row["feasible"]) + "," + str(row["found_at"]) + "\n")
    file.close()

    # ---------- convergence plot of every setting (average of its 20 runs) ----------
    file_names = ["ga_given", "ga_population_30", "ga_population_90", "ga_mutation_0.02",
                  "ga_mutation_0.06", "grasp_given", "grasp_update_13", "grasp_update_38",
                  "grasp_power_4", "grasp_power_12"]
    curves = []
    for s in range(len(settings)):
        curve = average_curve(all_rows[s])
        curves.append(curve)
        if settings[s][0] == "GA":
            first_x = 0
            x_label = "Generation"
        else:
            first_x = 1
            x_label = "Iteration"
        title = (settings[s][0] + " - " + settings[s][1] + " = " + settings[s][3]
                 + " (" + settings[s][2] + "), average of " + str(NUM_RUNS) + " runs")
        if settings[s][2] == "given":
            title = settings[s][0] + " - given parameter values, average of " + str(NUM_RUNS) + " runs"
        plot_convergence(x_values(first_x, len(curve)), curve, [], x_label, "", title,
                         OUTPUT_FOLDER + "/convergence_" + file_names[s] + ".png")

    # ---------- one comparison figure per parameter ----------
    comparison_names = ["ga_population_size", "ga_mutation_rate", "grasp_update_period", "grasp_power"]
    for p in range(len(table_order)):
        three_curves = []
        labels = []
        for q in [1, 0, 2]:                     # low, given, high
            s = table_order[p][q]
            three_curves.append(curves[s])
            value = settings[s][3]
            if settings[s][2] == "given":
                value = given_values[p]
            labels.append(parameter_names[p] + " = " + value + "  (" + settings[s][2] + ")")
        method = settings[table_order[p][0]][0]
        if method == "GA":
            first_x = 0
            x_label = "Generation"
        else:
            first_x = 1
            x_label = "Iteration"
        plot_comparison(three_curves, labels, first_x, x_label,
                        method + " - effect of " + parameter_names[p].lower(),
                        OUTPUT_FOLDER + "/compare_" + comparison_names[p] + ".png")

    print()
    print("Saved in", OUTPUT_FOLDER + ":")
    print("  sensitivity_summary.csv, sensitivity_all_runs.csv,")
    print("  10 convergence plots (convergence_*.png) and 4 comparison plots (compare_*.png)")


# =====================================================================
# SECTION 8: MAIN PROGRAM
# =====================================================================

# ---------------------------------------------------------------------
# Reference value for the gap (rule of the instructions):
#   - the optimal value if the solver proved optimality;
#   - otherwise the smallest of: the best solver value and the best feasible
#     value found by the heuristics.
#   named_rows = list of [method name, rows of runs]
# ---------------------------------------------------------------------
def choose_reference(mip, named_rows):
    if mip is not None and mip["status"] == "Optimal":
        return mip["best_cost"], "optimal value proved by the solver"

    reference_value = -1.0
    reference_source = ""
    reason = "solver not optimal"
    if mip is None:
        reason = "solver not run"
    if mip is not None and mip["best_cost"] is not None:
        reference_value = mip["best_cost"]
        reference_source = "best value found by the solver (not proved optimal)"
    for m in range(len(named_rows)):
        rows = named_rows[m][1]
        for k in range(len(rows)):
            row = rows[k]
            if row["feasible"] and (reference_value < 0 or row["best_cost"] < reference_value):
                reference_value = row["best_cost"]
                reference_source = "best value found by the " + named_rows[m][0] + " (" + reason + ")"
    return reference_value, reference_source


# ---------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------
if __name__ == "__main__":
    if not os.path.isdir("results"):
        os.mkdir("results")
    data = read_data(FILE_NAME)
    print("Data read:", data["num_sites"], "candidate sites,", data["num_zones"], "districts")

    # =================== 1) Exact MIP model ===================
    mip = None
    if RUN_SOLVER:
        print()
        print("========== Exact MIP model (HiGHS, time limit", TIME_LIMIT, "s) ==========")
        mip = solve_mip(data, TIME_LIMIT, False)
        print("Solver status       :", mip["status"])
        if mip["assignment"] is None:
            print("No feasible solution was found within the time limit.")
            print("Lower bound         :", mip["lower_bound"])
        else:
            print("Best solution cost  :", round(mip["best_cost"], 2))
            print("Lower bound         :", round(mip["lower_bound"], 2))
            print("Gap (%)             :", round(mip["gap_percent"], 4))
            print("Open sites          :", mip["open_sites"])
            print("Run time (s)        :", round(mip["run_time"], 2))
            print("Check: our cost     :", round(total_cost(data, mip["assignment"]), 2))
            print("Check: excess       :", capacity_excess(data, mip["assignment"]), "tonnes")
            save_solver_csv(mip, "results/solver_result.csv")
            print("Saved to results/solver_result.csv")

    # =================== 2) Seed-1 runs and the 20 runs ===================
    ga_rows = None
    grasp_rows = None
    if RUN_BASELINE:
        # ---------- GA, seed 1: iteration table, map, convergence ----------
        print()
        print("========== GA, seed 1 ==========")
        ga_result = run_ga(data, seed=1, show=True)
        ga_open = []
        ga_open_sites = []
        for i in range(data["num_sites"]):
            ga_open.append(ga_result["best_chromosome"][i] == 1)
            if ga_result["best_chromosome"][i] == 1:
                ga_open_sites.append(i + 1)
        print("Best chromosome :", ga_result["best_chromosome"])
        print("Open sites      :", ga_open_sites)
        print("Best total cost :", round(ga_result["best_cost"], 2))
        print("Unassigned      :", ga_result["unassigned"])
        print("Run time (s)    :", round(ga_result["run_time"], 2))
        save_ga_history_csv(ga_result["history"], "results/ga_iterations.csv")
        plot_map(data, ga_result["best_assignment"], ga_open,
                 "GA - final solution (total cost $" + "{:,.1f}".format(ga_result["best_cost"]) + ")",
                 "results/ga_map.png")
        plot_ga_convergence(ga_result["history"], "GA - convergence (seed 1)",
                            "results/ga_convergence.png")
        if ga_result["unassigned"] == 0:
            # total_cost() counts only sites that serve districts; in the GA a site
            # with gene 1 is open (and pays its fixed cost) even if it serves no one
            ga_load = site_loads(data, ga_result["best_assignment"])
            extra_fixed = 0.0
            for i in range(data["num_sites"]):
                if ga_open[i] and ga_load[i] == 0:
                    extra_fixed = extra_fixed + data["fixed_cost"][i]
            checked_cost = total_cost(data, ga_result["best_assignment"]) + extra_fixed
            print("Check: recomputed cost:", round(checked_cost, 2))
            print("Check: capacity excess:", capacity_excess(data, ga_result["best_assignment"]), "tonnes")
        print("Saved: results/ga_iterations.csv, results/ga_map.png, results/ga_convergence.png")

        # ---------- GRASP, seed 1: iteration table, map, convergence ----------
        print()
        print("========== Reactive GRASP, seed 1 ==========")
        grasp_result = run_grasp(data, seed=1, show=True)
        grasp_load = site_loads(data, grasp_result["best_assignment"])
        grasp_open = []
        for i in range(data["num_sites"]):
            grasp_open.append(grasp_load[i] > 0)
        rounded_probs = []
        for k in range(len(grasp_result["final_probabilities"])):
            rounded_probs.append(round(grasp_result["final_probabilities"][k], 3))
        print("Open sites          :", grasp_result["open_sites"])
        print("Best total cost     :", round(grasp_result["best_cost"], 2))
        print("Iterations performed:", grasp_result["iterations"])
        print("Final alpha probs   :", rounded_probs)
        print("Run time (s)        :", round(grasp_result["run_time"], 2))
        save_grasp_history_csv(grasp_result["history"], "results/grasp_iterations.csv")
        plot_map(data, grasp_result["best_assignment"], grasp_open,
                 "Reactive GRASP - final solution (total cost $" + "{:,.1f}".format(grasp_result["best_cost"]) + ")",
                 "results/grasp_map.png")
        plot_grasp_convergence(grasp_result["history"], "Reactive GRASP - convergence (seed 1)",
                               "results/grasp_convergence.png")
        print("Check: recomputed cost:", round(total_cost(data, grasp_result["best_assignment"]), 2))
        print("Check: capacity excess:", capacity_excess(data, grasp_result["best_assignment"]), "tonnes")
        print("Saved: results/grasp_iterations.csv, results/grasp_map.png, results/grasp_convergence.png")

        # ---------- 20 runs of each heuristic with the given parameters ----------
        print()
        print("========== 20 runs of each heuristic ==========")
        print("Running the GA", NUM_RUNS, "times ...")
        ga_rows = run_ga_many(data, NUM_RUNS, POPULATION_SIZE, MUTATION_RATE, True)
        print("Running the Reactive GRASP", NUM_RUNS, "times ...")
        grasp_rows = run_grasp_many(data, NUM_RUNS, UPDATE_EVERY, POWER, True)

    # =================== 3) Parameter experiments ===================
    settings = None
    sensitivity_rows = None
    if RUN_SENSITIVITY:
        print()
        print("========== Parameter experiments ==========")
        settings = sensitivity_settings()
        sensitivity_rows = []
        for s in range(len(settings)):
            method = settings[s][0]
            values = settings[s][4]
            if settings[s][2] == "given" and method == "GA" and ga_rows is not None:
                print("Setting", s + 1, "of", len(settings), ": GA - given values (the 20 runs above are used)")
                sensitivity_rows.append(ga_rows)
                continue
            if settings[s][2] == "given" and method == "GRASP" and grasp_rows is not None:
                print("Setting", s + 1, "of", len(settings), ": GRASP - given values (the 20 runs above are used)")
                sensitivity_rows.append(grasp_rows)
                continue
            print("Setting", s + 1, "of", len(settings), ":", method, "-", settings[s][1],
                  "=", settings[s][3], "(" + settings[s][2] + ") ...")
            if method == "GA":
                rows = run_ga_many(data, NUM_RUNS, values[0], values[1], False)
            else:
                rows = run_grasp_many(data, NUM_RUNS, values[0], values[1], False)
            sensitivity_rows.append(rows)

    # =================== 4) Reference value, summaries and gap ===================
    named_rows = []
    if ga_rows is not None:
        named_rows.append(["GA", ga_rows])
    if grasp_rows is not None:
        named_rows.append(["Reactive GRASP", grasp_rows])
    if sensitivity_rows is not None:
        for s in range(len(settings)):
            named_rows.append([settings[s][0], sensitivity_rows[s]])

    if len(named_rows) > 0:
        reference_value, reference_source = choose_reference(mip, named_rows)
        print()
        print("Reference value:", round(reference_value, 2), "-", reference_source)

        if RUN_BASELINE:
            ga_summary = summarize(ga_rows, reference_value)
            grasp_summary = summarize(grasp_rows, reference_value)
            save_runs_csv(ga_rows, "generation", reference_value, "results/ga_20_runs.csv")
            save_runs_csv(grasp_rows, "iteration", reference_value, "results/grasp_20_runs.csv")
            save_summary_csv(["GA", "Reactive GRASP"], [ga_summary, grasp_summary], reference_value,
                             reference_source, "results/summary_20_runs.csv")
            print()
            print_summary("GA (" + str(NUM_RUNS) + " runs)", ga_summary)
            print_summary("Reactive GRASP (" + str(NUM_RUNS) + " runs)", grasp_summary)
            if ga_summary["feasible_runs"] < NUM_RUNS or grasp_summary["feasible_runs"] < NUM_RUNS:
                print("WARNING: some runs ended with an infeasible solution - see the feasible column.")
            print("Saved: results/ga_20_runs.csv, results/grasp_20_runs.csv, results/summary_20_runs.csv")

        if RUN_SENSITIVITY:
            save_sensitivity_outputs(settings, sensitivity_rows, reference_value, reference_source)

    print()
    print("Done.")
