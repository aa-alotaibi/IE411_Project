# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Part 5: Graphs
#   - Location-allocation map of the final solution
#   - Convergence plot: best objective value versus iteration number
# =====================================================================

import os
import matplotlib
matplotlib.use("Agg")                  # save the figures to files without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from data_solver import read_data, total_cost, site_loads, capacity_excess, FILE_NAME
import ga
import grasp

# Colours used in all figures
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
if __name__ == "__main__":
    if not os.path.isdir("results"):
        os.mkdir("results")
    data = read_data(FILE_NAME)

    # ---------- GA: a site is open if its gene is 1 ----------
    ga_result = ga.run_ga(data, seed=1, show=False)
    ga_open = []
    for i in range(data["num_sites"]):
        ga_open.append(ga_result["best_chromosome"][i] == 1)
    plot_map(data, ga_result["best_assignment"], ga_open,
             "GA - final solution (total cost $" + "{:,.1f}".format(ga_result["best_cost"]) + ")",
             "results/ga_map.png")
    plot_ga_convergence(ga_result["history"], "GA - convergence (seed 1)",
                        "results/ga_convergence.png")

    # ---------- GRASP: a site is open if at least one district is assigned to it ----------
    grasp_result = grasp.run_grasp(data, seed=1, show=False)
    grasp_load = site_loads(data, grasp_result["best_assignment"])
    grasp_open = []
    for i in range(data["num_sites"]):
        grasp_open.append(grasp_load[i] > 0)
    plot_map(data, grasp_result["best_assignment"], grasp_open,
             "Reactive GRASP - final solution (total cost $" + "{:,.1f}".format(grasp_result["best_cost"]) + ")",
             "results/grasp_map.png")
    plot_grasp_convergence(grasp_result["history"], "Reactive GRASP - convergence (seed 1)",
                           "results/grasp_convergence.png")

    # ---------- Checks: the plotted solutions are the ones the algorithms reported ----------
    print("GA    recorded cost  :", round(ga_result["best_cost"], 2))
    if ga_result["unassigned"] == 0:
        # total_cost() counts only sites that serve districts; in the GA a site
        # with gene 1 is open (and pays its fixed cost) even if it serves no one
        ga_load = site_loads(data, ga_result["best_assignment"])
        extra_fixed = 0.0
        for i in range(data["num_sites"]):
            if ga_open[i] and ga_load[i] == 0:
                extra_fixed = extra_fixed + data["fixed_cost"][i]
        checked_cost = total_cost(data, ga_result["best_assignment"]) + extra_fixed
        print("GA    recomputed cost:", round(checked_cost, 2))
        print("GA    capacity excess:", capacity_excess(data, ga_result["best_assignment"]), "tonnes")
        print("GA    unassigned     : 0")
    else:
        print("GA    unassigned districts:", ga_result["unassigned"])
    print("GRASP recorded cost  :", round(grasp_result["best_cost"], 2))
    print("GRASP recomputed cost:", round(total_cost(data, grasp_result["best_assignment"]), 2))
    print("GRASP capacity excess:", capacity_excess(data, grasp_result["best_assignment"]), "tonnes")
    print("Saved: results/ga_map.png, results/ga_convergence.png,")
    print("       results/grasp_map.png, results/grasp_convergence.png")
