#define _USE_MATH_DEFINES
#include <cmath>
#include "mesh.h"
#include "fem.h"
#include "band_lu.h"
#include "los_solver.h"
#include <chrono>
#include <clocale>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct ProblemParams {
    double omega;
    double lambda;
    double chi;
    double sigma;
};

struct ReducedSystem {
    CSRMatrix A;
    std::vector<double> rhs;
    std::vector<int> free_nodes;
};

struct SolveStats {
    bool solved = false;
    double time_ms = 0.0;
    int iterations = 0;
    double residual = 0.0;
    double error_norm = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> x;
    std::string note;
};

void configureConsole() {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
    std::setlocale(LC_ALL, ".UTF8");
}

std::vector<double> makeNodes(int n, bool quadratic) {
    std::vector<double> values(n);
    for (int i = 0; i < n; ++i) {
        double t = static_cast<double>(i) / (n - 1);
        values[i] = quadratic ? t * t : t;
    }
    return values;
}

bool isBoundary(const Point& p) {
    return std::abs(p.x) < 1e-12 || std::abs(p.x - 1.0) < 1e-12
        || std::abs(p.y) < 1e-12 || std::abs(p.y - 1.0) < 1e-12
        || std::abs(p.z) < 1e-12 || std::abs(p.z - 1.0) < 1e-12;
}

double exactUs(double x, double y, double z) {
    return std::sin(M_PI * x) * std::sin(M_PI * y) * std::sin(M_PI * z);
}

double exactUc(double, double, double) {
    return 0.0;
}

std::vector<double> exactVector(const Mesh& mesh) {
    std::vector<double> values(2 * mesh.points.size(), 0.0);
    for (size_t i = 0; i < mesh.points.size(); ++i) {
        const Point& p = mesh.getPoint(static_cast<int>(i));
        values[2 * i] = exactUs(p.x, p.y, p.z);
        values[2 * i + 1] = exactUc(p.x, p.y, p.z);
    }
    return values;
}

ReducedSystem reduceSystem(const FEMSystem& full, const Mesh& mesh,
    const std::vector<double>& dirichlet_values) {
    ReducedSystem reduced;
    for (size_t i = 0; i < mesh.points.size(); ++i) {
        if (!isBoundary(mesh.getPoint(static_cast<int>(i))))
            reduced.free_nodes.push_back(static_cast<int>(i));
    }

    int n_free = static_cast<int>(reduced.free_nodes.size());
    std::vector<int> glob_to_local(full.n_eq, -1);
    for (int k = 0; k < n_free; ++k) {
        int node = reduced.free_nodes[k];
        glob_to_local[2 * node] = 2 * k;
        glob_to_local[2 * node + 1] = 2 * k + 1;
    }

    std::vector<std::vector<std::pair<int, double>>> rows(2 * n_free);
    reduced.rhs.assign(2 * n_free, 0.0);

    for (int row = 0; row < full.n_eq; ++row) {
        int local_row = glob_to_local[row];
        if (local_row < 0)
            continue;

        double rhs = full.rhs[row];
        for (int jj = full.A.row_ptr[row]; jj < full.A.row_ptr[row + 1]; ++jj) {
            int col = full.A.col_ind[jj];
            double a = full.A.values[jj];
            int local_col = glob_to_local[col];
            if (local_col < 0)
                rhs -= a * dirichlet_values[col];
            else
                rows[local_row].push_back({ local_col, a });
        }
        reduced.rhs[local_row] = rhs;
    }

    reduced.A.buildFromSorted(rows);
    return reduced;
}

std::vector<double> expandSolution(const Mesh& mesh, const ReducedSystem& reduced,
    const std::vector<double>& reduced_solution, const std::vector<double>& dirichlet) {
    std::vector<double> full_solution = dirichlet;
    for (size_t k = 0; k < reduced.free_nodes.size(); ++k) {
        int node = reduced.free_nodes[k];
        full_solution[2 * node] = reduced_solution[2 * k];
        full_solution[2 * node + 1] = reduced_solution[2 * k + 1];
    }
    return full_solution;
}

double relativeResidual(const CSRMatrix& A, const std::vector<double>& b, const std::vector<double>& x) {
    std::vector<double> ax;
    A.matVec(x, ax);
    double nr = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        double r = b[i] - ax[i];
        nr += r * r;
        nb += b[i] * b[i];
    }
    if (nb < 1e-30)
        nb = 1.0;
    return std::sqrt(nr / nb);
}

double errorNorm(const std::vector<double>& solution, const std::vector<double>& exact) {
    double sum = 0.0;
    for (size_t i = 0; i < solution.size(); ++i) {
        double d = solution[i] - exact[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

SolveStats solveLU(const CSRMatrix& A, const std::vector<double>& rhs, int max_unknowns) {
    SolveStats stats;
    if (A.n > max_unknowns) {
        stats.note = "LU skipped: matrix is too large for band storage";
        return stats;
    }

    auto start = std::chrono::high_resolution_clock::now();
    BandLUSolver solver(A);
    solver.solve(rhs, stats.x);
    auto finish = std::chrono::high_resolution_clock::now();

    stats.solved = true;
    stats.time_ms = std::chrono::duration<double, std::milli>(finish - start).count();
    stats.residual = relativeResidual(A, rhs, stats.x);
    return stats;
}

SolveStats solveLOS(const CSRMatrix& A, const std::vector<double>& rhs, double tol, int max_iter) {
    SolveStats stats;
    auto start = std::chrono::high_resolution_clock::now();
    DiagPreconditioner precond(A);
    stats.iterations = LOS_solve(A, rhs, stats.x, tol, max_iter, precond, false, &stats.residual);
    auto finish = std::chrono::high_resolution_clock::now();

    stats.solved = stats.residual <= tol;
    stats.time_ms = std::chrono::duration<double, std::milli>(finish - start).count();
    if (!stats.solved)
        stats.note = "LOS did not reach tolerance";
    return stats;
}

FEMSystem assembleProblem(const Mesh& mesh, const ProblemParams& p) {
    auto lambda_func = [p](double, double, double) { return p.lambda; };
    auto chi_func = [p](double, double, double) { return p.chi; };
    auto sigma_func = [p](double, double, double) { return p.sigma; };
    auto f_s_func = [p](double x, double y, double z) {
        double us = exactUs(x, y, z);
        double uc = exactUc(x, y, z);
        return (3.0 * p.lambda * M_PI * M_PI - p.omega * p.omega * p.chi) * us
            - p.omega * p.sigma * uc;
    };
    auto f_c_func = [p](double x, double y, double z) {
        double us = exactUs(x, y, z);
        double uc = exactUc(x, y, z);
        return (3.0 * p.lambda * M_PI * M_PI - p.omega * p.omega * p.chi) * uc
            + p.omega * p.sigma * us;
    };

    FEMSystem system(static_cast<int>(mesh.points.size()));
    assembleSystem(mesh, p.omega, lambda_func, chi_func, sigma_func, f_s_func, f_c_func, system);
    return system;
}

std::string valueOrDash(bool ok, double value) {
    if (!ok)
        return "-";
    std::ostringstream ss;
    ss << std::scientific << std::setprecision(4) << value;
    return ss.str();
}

void printRow(const ProblemParams& p, const SolveStats& los, const SolveStats& lu) {
    std::cout << std::scientific << std::setprecision(4)
        << p.omega << " | "
        << p.lambda << " | "
        << p.chi << " | "
        << p.sigma << " | "
        << los.time_ms << " | "
        << los.error_norm << " | ";
    if (lu.solved) {
        std::cout << lu.time_ms << " | " << lu.error_norm;
    }
    else {
        std::cout << "- | -";
    }
    std::cout << std::defaultfloat << "\n";
}

void printHeader(const std::string& title, int nx, int ny, int nz, int unknowns) {
    std::cout << "\n" << title << " (" << nx << "x" << ny << "x" << nz
        << ", неизвестных: " << unknowns << ")\n";
    std::cout << "ω | λ | χ | σ | время LOS, мс | ||u-u*|| LOS | время LU, мс | ||u-u*|| LU\n";
    std::cout << "--|---|---|---|---------------|--------------|-------------|-------------\n";
}

void writeSolution(const Mesh& mesh, const std::vector<double>& solution, const std::string& file_name) {
    std::ofstream out(file_name);
    out << std::setprecision(15);
    for (size_t i = 0; i < mesh.points.size(); ++i) {
        const Point& p = mesh.getPoint(static_cast<int>(i));
        out << p.x << " " << p.y << " " << p.z << " "
            << solution[2 * i] << " " << solution[2 * i + 1] << "\n";
    }
}

void runSingle() {
    ProblemParams p{ M_PI, 1.0, 0.0, 1.0 };
    Mesh mesh(makeNodes(10, true), makeNodes(10, false), makeNodes(10, false));
    FEMSystem system = assembleProblem(mesh, p);
    std::vector<double> exact = exactVector(mesh);
    ReducedSystem reduced = reduceSystem(system, mesh, exact);

    SolveStats lu = solveLU(reduced.A, reduced.rhs, (std::numeric_limits<int>::max)());
    SolveStats los = solveLOS(reduced.A, reduced.rhs, 1e-8, 10000);
    std::vector<double> full_lu = expandSolution(mesh, reduced, lu.x, exact);
    std::vector<double> full_los = expandSolution(mesh, reduced, los.x, exact);
    lu.error_norm = errorNorm(full_lu, exact);
    los.error_norm = errorNorm(full_los, exact);

    printHeader("Обычный 3D расчет", mesh.nx, mesh.ny, mesh.nz, reduced.A.n);
    printRow(p, los, lu);
    writeSolution(mesh, full_lu, "solution3d.txt");
    std::cout << "Решение сохранено в solution3d.txt\n";
}

void runStudy() {
    struct GridCase { std::string name; int n; int los_max_iter; bool allow_lu; };
    const std::vector<GridCase> grids = {
        { "small_512", 8, 10000, true },
        { "small_1000", 10, 10000, true },
        { "large_21952", 28, 1500, false },
        { "large_50653", 37, 700, false },
    };

    const std::vector<ProblemParams> params = {
        { M_PI, 1.0, 0.0, 1.0 },
        { 1e-4, 1.0, 8.8e-12, 0.0 },
        { 1.0, 1e4, 1e-10, 1e4 },
        { 1e4, 8e5, 1e-10, 1e8 },
    };

    std::ofstream csv("study3d_results.csv");
    csv << "\xEF\xBB\xBF";
    csv << "grid;nx;ny;nz;nodes;free_unknowns;omega;lambda;chi;sigma;"
        << "time_LOS_ms;error_LOS;iterations_LOS;residual_LOS;"
        << "time_LU_ms;error_LU;residual_LU;note\n";

    constexpr double tol = 1e-8;
    constexpr int max_lu_unknowns = 6000;

    for (const auto& grid : grids) {
        Mesh mesh(makeNodes(grid.n, true), makeNodes(grid.n, false), makeNodes(grid.n, false));
        std::vector<double> exact = exactVector(mesh);

        int preview_unknowns = 2 * (grid.n - 2) * (grid.n - 2) * (grid.n - 2);
        printHeader("3D исследование: " + grid.name, grid.n, grid.n, grid.n, preview_unknowns);

        for (const ProblemParams& p : params) {
            FEMSystem system = assembleProblem(mesh, p);
            ReducedSystem reduced = reduceSystem(system, mesh, exact);

            SolveStats los = solveLOS(reduced.A, reduced.rhs, tol, grid.los_max_iter);
            std::vector<double> full_los = expandSolution(mesh, reduced, los.x, exact);
            los.error_norm = errorNorm(full_los, exact);

            SolveStats lu;
            if (grid.allow_lu)
                lu = solveLU(reduced.A, reduced.rhs, max_lu_unknowns);
            else
                lu.note = "LU skipped for large 3D grid";

            if (lu.solved) {
                std::vector<double> full_lu = expandSolution(mesh, reduced, lu.x, exact);
                lu.error_norm = errorNorm(full_lu, exact);
            }

            printRow(p, los, lu);

            csv << grid.name << ";" << grid.n << ";" << grid.n << ";" << grid.n << ";"
                << mesh.points.size() << ";" << reduced.A.n << ";"
                << std::scientific << p.omega << ";" << p.lambda << ";" << p.chi << ";" << p.sigma << ";"
                << los.time_ms << ";" << los.error_norm << ";" << los.iterations << ";" << los.residual << ";";
            if (lu.solved) {
                csv << lu.time_ms << ";" << lu.error_norm << ";" << lu.residual << ";";
            }
            else {
                csv << ";;;";
            }
            csv << (lu.note.empty() ? los.note : lu.note) << std::defaultfloat << "\n";
            csv.flush();
        }
    }

    std::cout << "\nCSV таблица сохранена в study3d_results.csv\n";
}

int main(int argc, char* argv[]) {
    try {
        configureConsole();
        if (argc > 1 && std::string(argv[1]) == "--study")
            runStudy();
        else
            runSingle();
    }
    catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
