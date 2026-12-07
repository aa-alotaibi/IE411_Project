# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Part 7: Parameter experiments (sensitivity analysis)
#
# Two parameters of each heuristic are tested at a lower and a higher value
# (about -50% and +50% of the given value). Only one parameter is changed at
# a time; all other parameters and the termination criteria stay the same.
# Every setting is run 20 times (seeds 1 ... 20).
#
#   GA    : population size        60   -> 30 and 90
#           mutation rate          0.04 -> 0.02 and 0.06
#   GRASP : alpha update period    25   -> 13 and 38 (12.5 and 37.5 rounded)
#           power in q_k = (f*/A_k)^power   8 -> 4 and 12
# Termination criteria are not changed: GA 300 generations;
# GRASP 150 iterations or 50 iterations without improvement.
# The convergence plot of each setting is the AVERAGE of its 20 runs.
# =====================================================================

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from data_solver import read_data, capacity_excess, FILE_NAME
import ga
import grasp
import solver
from experiments import summarize, first_time_best_found, NUM_RUNS
from plots import plot_convergence

OUTPUT_FOLDER = "results/sensitivity"


# ---------------------------------------------------------------------
# One GA setting: NUM_RUNS runs with the given population size and mutation rate
# ---------------------------------------------------------------------
def run_ga_setting(data, population_size, mutation_rate):
    rows = []
    for run in range(1, NUM_RUNS + 1):
        result = ga.run_ga(data, population_size=population_size, mutation_rate=mutation_rate,
                           seed=run, show=False)
        feasible = False
        if result["unassigned"] == 0:
            if capacity_excess(data, result["best_assignment"]) == 0:
                feasible = True
        curve = []
        for row in result["history"]:
            curve.append(row["best_so_far"])
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "generation"),
            "curve": curve,
        })
    return rows


# ---------------------------------------------------------------------
# One GRASP setting: NUM_RUNS runs with the given update period and power
# ---------------------------------------------------------------------
def run_grasp_setting(data, update_every, power):
    rows = []
    for run in range(1, NUM_RUNS + 1):
        result = grasp.run_grasp(data, update_every=update_every, power=power,
                                 seed=run, show=False)
        feasible = False
        if capacity_excess(data, result["best_assignment"]) == 0:
            feasible = True
        curve = []
        for row in result["history"]:
            curve.append(row["best_so_far"])
        rows.append({
            "run": run,
            "best_cost": result["best_cost"],
            "run_time": result["run_time"],
            "feasible": feasible,
            "found_at": first_time_best_found(result["history"], "iteration"),
            "curve": curve,
        })
    return rows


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
if __name__ == "__main__":
    if not os.path.isdir("results"):
        os.mkdir("results")
    if not os.path.isdir(OUTPUT_FOLDER):
        os.mkdir(OUTPUT_FOLDER)
    data = read_data(FILE_NAME)

    # ---------- the settings (one parameter changed at a time) ----------
    # each setting: [method, parameter, level, value text, values used]
    base_pop = ga.POPULATION_SIZE
    base_mut = ga.MUTATION_RATE
    base_update = grasp.UPDATE_EVERY
    base_power = grasp.POWER
    settings = [
        ["GA", "Population size", "given", str(base_pop), [base_pop, base_mut]],
        ["GA", "Population size", "low (-50%)", "30", [30, base_mut]],
        ["GA", "Population size", "high (+50%)", "90", [90, base_mut]],
        ["GA", "Mutation rate", "low (-50%)", "0.02", [base_pop, 0.02]],
        ["GA", "Mutation rate", "high (+50%)", "0.06", [base_pop, 0.06]],
        ["GRASP", "Alpha update period", "given", str(base_update), [base_update, base_power]],
        ["GRASP", "Alpha update period", "low (-50%)", "13", [13, base_power]],
        ["GRASP", "Alpha update period", "high (+50%)", "38", [38, base_power]],
        ["GRASP", "Power", "low (-50%)", "4", [base_update, 4]],
        ["GRASP", "Power", "high (+50%)", "12", [base_update, 12]],
    ]

    # ---------- run every setting 20 times ----------
    all_rows = []
    for s in range(len(settings)):
        method = settings[s][0]
        values = settings[s][4]
        print("Setting", s + 1, "of", len(settings), ":", method, "-", settings[s][1],
              "=", settings[s][3], "(" + settings[s][2] + ") ...")
        if method == "GA":
            rows = run_ga_setting(data, values[0], values[1])
        else:
            rows = run_grasp_setting(data, values[0], values[1])
        all_rows.append(rows)

    # ---------- reference value (same rule as in experiments.py) ----------
    mip = solver.solve_mip(data, solver.TIME_LIMIT, False)
    if mip["status"] == "Optimal":
        reference_value = mip["best_cost"]
        reference_source = "optimal value proved by the solver"
    else:
        reference_value = -1.0
        reference_source = "best value found (solver not optimal)"
        if mip["best_cost"] is not None:
            reference_value = mip["best_cost"]
        for s in range(len(all_rows)):
            for k in range(len(all_rows[s])):
                row = all_rows[s][k]
                if row["feasible"] and (reference_value < 0 or row["best_cost"] < reference_value):
                    reference_value = row["best_cost"]

    # ---------- summary table (one row per setting; the given setting is shown
    #            under both parameters of its method) ----------
    table_order = [[0, 1, 2], [0, 3, 4], [5, 6, 7], [5, 8, 9]]
    parameter_names = ["Population size", "Mutation rate", "Alpha update period", "Power"]
    given_values = [str(base_pop), str(base_mut), str(base_update), str(base_power)]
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
