# =====================================================================
# IE 411 Course Project - Group 3 - Problem 6
# Waste transfer stations: Single Source Capacitated Facility Location
#
# Part 1: Reading the data from Excel + the cost function
# =====================================================================

import openpyxl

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
if __name__ == "__main__":
    data = read_data(FILE_NAME)

    total_demand = 0.0
    for j in range(data["num_zones"]):
        total_demand = total_demand + data["demand"][j]
    total_capacity = 0.0
    for i in range(data["num_sites"]):
        total_capacity = total_capacity + data["capacity"][i]

    print("Number of sites    :", data["num_sites"])
    print("Number of districts:", data["num_zones"])
    print("Total demand       :", total_demand, "tonnes/day")
    print("Total capacity     :", total_capacity, "tonnes/day")
    print("Site 1  ->  fixed cost", data["fixed_cost"][0], ", capacity", data["capacity"][0])
    print("Distance S1 to Z1  :", data["distance"][0][0], "km")

    # Test solution: every district goes to its nearest site (ignores capacity)
    test_assignment = []
    for j in range(data["num_zones"]):
        best_site = 0
        for i in range(1, data["num_sites"]):
            if data["distance"][i][j] < data["distance"][best_site][j]:
                best_site = i
        test_assignment.append(best_site)

    print("Test (nearest site) total cost:", round(total_cost(data, test_assignment), 2))
    print("Test capacity excess          :", capacity_excess(data, test_assignment), "tonnes")
