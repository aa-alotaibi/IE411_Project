# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Part 2: Genetic Algorithm (GA)
#
# Solution representation: a list of 0/1 with one entry per site.
#   chromosome[i] = 1  -> site i is opened (we pay its fixed cost)
#   chromosome[i] = 0  -> site i is closed
# =====================================================================

import os
import random
import time
import csv
from data_solver import read_data, transport_cost, FILE_NAME

# ----------------------- GA parameters (from the table) -----------------------
POPULATION_SIZE = 60
NUM_GENERATIONS = 300
CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.04          # probability of flipping each gene
OPEN_PROBABILITY = 0.4        # initial population: each site opened with prob. 0.4
NUM_ELITES = 2                # best chromosomes copied unchanged
PENALTY = 1000000             # 10^6 for every district that cannot be assigned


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
            cost = cost + PENALTY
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
def save_history_csv(history, file_name):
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
if __name__ == "__main__":
    data = read_data(FILE_NAME)
    result = run_ga(data, seed=1)

    open_sites = []
    for i in range(data["num_sites"]):
        if result["best_chromosome"][i] == 1:
            open_sites.append(i + 1)

    print()
    print("Best chromosome :", result["best_chromosome"])
    print("Open sites      :", open_sites)
    print("Best total cost :", round(result["best_cost"], 2))
    print("Unassigned      :", result["unassigned"])
    print("Run time (s)    :", round(result["run_time"], 2))
    if not os.path.isdir("results"):
        os.mkdir("results")               # create the results folder if it is missing
    save_history_csv(result["history"], "results/ga_iterations.csv")
    print("Iteration table saved to results/ga_iterations.csv")
