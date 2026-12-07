# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Waste transfer stations: Single Source Capacitated Facility Location
#
# Part 4: Exact MIP model solved with the HiGHS solver (time limit 1 hour)
#
# Model:
#   y[i]    = 1 if site i is opened, 0 otherwise
#   x[i][j] = 1 if district j is served by site i, 0 otherwise
#
#   min  sum_i f[i] y[i] + sum_i sum_j 40 d[i][j] h[j] x[i][j]
#   s.t. sum_i x[i][j] = 1                for every district j  (single source)
#        sum_j h[j] x[i][j] <= C[i] y[i]  for every site i      (capacity)
#        x[i][j] <= y[i]                  for every i, j        (linking)
#        x, y binary
# =====================================================================

import os
import time
import highspy
from data_solver import read_data, transport_cost, total_cost, capacity_excess, FILE_NAME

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
if __name__ == "__main__":
    data = read_data(FILE_NAME)
    result = solve_mip(data, TIME_LIMIT, False)

    print("Solver status       :", result["status"])
    if result["assignment"] is None:
        print("No feasible solution was found within the time limit.")
        print("Lower bound         :", result["lower_bound"])
        exit()

    print("Best solution cost  :", round(result["best_cost"], 2))
    print("Lower bound         :", round(result["lower_bound"], 2))
    print("Gap (%)             :", round(result["gap_percent"], 4))
    print("Open sites          :", result["open_sites"])
    print("Run time (s)        :", round(result["run_time"], 2))

    # Check the solver answer with our own cost function
    print("Check: our cost     :", round(total_cost(data, result["assignment"]), 2))
    print("Check: excess       :", capacity_excess(data, result["assignment"]), "tonnes")

    if not os.path.isdir("results"):
        os.mkdir("results")               # create the results folder if it is missing
    save_solver_csv(result, "results/solver_result.csv")
    print("Saved to results/solver_result.csv")
