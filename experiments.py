# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Part 6: Experiments
#   - 20 independent runs of each heuristic (seeds 1 ... 20)
#   - Summary: best, average, worst, standard deviation, average run time
#   - Gap (%) = 100 x (heuristic value - reference value) / reference value
# =====================================================================

import os
from data_solver import read_data, capacity_excess, FILE_NAME
import ga
import grasp
import solver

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
# Run the GA NUM_RUNS times (seed = run number) and keep one row per run
# ---------------------------------------------------------------------
def run_ga_many(data, num_runs):
    rows = []
    for run in range(1, num_runs + 1):
        result = ga.run_ga(data, seed=run, show=False)
        open_sites = []
        for i in range(data["num_sites"]):
            if result["best_chromosome"][i] == 1:
                open_sites.append(i + 1)
        # feasible = every district assigned and no site above its capacity
        feasible = False
        if result["unassigned"] == 0:
            if capacity_excess(data, result["best_assignment"]) == 0:
                feasible = True
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "generation"),
            "open_sites": open_sites,
            "history": result["history"],
        })
        print("  GA    run", run, ": cost", round(result["best_cost"], 2),
              "| time", round(result["run_time"], 2), "s")
    return rows


# ---------------------------------------------------------------------
# Run the Reactive GRASP NUM_RUNS times (seed = run number)
# ---------------------------------------------------------------------
def run_grasp_many(data, num_runs):
    rows = []
    for run in range(1, num_runs + 1):
        result = grasp.run_grasp(data, seed=run, show=False)
        # feasible = no site above its capacity
        feasible = False
        if capacity_excess(data, result["best_assignment"]) == 0:
            feasible = True
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "iteration"),
            "open_sites": result["open_sites"],
            "history": result["history"],
        })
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
if __name__ == "__main__":
    if not os.path.isdir("results"):
        os.mkdir("results")
    data = read_data(FILE_NAME)

    # ---------- 20 runs of each heuristic ----------
    print("Running the GA", NUM_RUNS, "times ...")
    ga_rows = run_ga_many(data, NUM_RUNS)
    print("Running the Reactive GRASP", NUM_RUNS, "times ...")
    grasp_rows = run_grasp_many(data, NUM_RUNS)

    # ---------- Reference value for the gap (rule of the instructions) ----------
    # If the solver proved optimality -> the optimal value.
    # Otherwise -> the smallest of: best solver value, best GA value, best GRASP value.
    mip = solver.solve_mip(data, solver.TIME_LIMIT, False)
    if mip["status"] == "Optimal":
        reference_value = mip["best_cost"]
        reference_source = "optimal value proved by the solver"
    else:
        reference_value = -1.0
        reference_source = ""
        if mip["best_cost"] is not None:
            reference_value = mip["best_cost"]
            reference_source = "best value found by the solver (not proved optimal)"
        all_rows = [ga_rows, grasp_rows]
        all_names = ["GA", "Reactive GRASP"]
        for m in range(2):
            for k in range(len(all_rows[m])):
                row = all_rows[m][k]
                if row["feasible"] and (reference_value < 0 or row["best_cost"] < reference_value):
                    reference_value = row["best_cost"]
                    reference_source = "best value found by the " + all_names[m] + " (solver not optimal)"
    print()
    print("Reference value:", round(reference_value, 2), "-", reference_source)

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
    print()
    print("Saved: results/ga_20_runs.csv, results/grasp_20_runs.csv, results/summary_20_runs.csv")
