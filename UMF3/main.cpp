#define _USE_MATH_DEFINES   // для Visual Studio
#include <cmath>
#include "mesh.h"
#include "fem.h"
#include "band_lu.h"
#include "los_solver.h"
#include <iostream>
#include <fstream>
#include <chrono>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Параметры задачи (вариант 5: χ=0, σ=1, λ=1)
double lambda_func(double x, double y) { return 1.0; }
double chi_func(double x, double y) { return 0.0; }
double sigma_func(double x, double y) { return 1.0; }
double f_s_func(double x, double y) { return 0.0; }
double f_c_func(double x, double y) { return 2.0 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y); }

// Определяем граничные узлы (условие Дирихле на x=0 и x=1)
std::vector<int> getFreeNodes(const Mesh& mesh) {
    std::vector<bool> is_boundary(mesh.points.size(), false);
    for (size_t i = 0; i < mesh.points.size(); ++i) {
        const Point& p = mesh.getPoint(i);
        if (std::abs(p.x) < 1e-12 || std::abs(p.x - 1.0) < 1e-12)
            is_boundary[i] = true;
    }
    std::vector<int> free_nodes;
    for (size_t i = 0; i < mesh.points.size(); ++i)
        if (!is_boundary[i]) free_nodes.push_back(i);
    return free_nodes;
}

// Построение приведённой системы (только свободные узлы)
void reduceSystem(const FEMSystem& full, const std::vector<int>& free_nodes,
    CSRMatrix& A_red, std::vector<double>& rhs_red) {
    int n_free = free_nodes.size();
    int full_eq = full.n_eq;
    std::vector<int> glob_to_local(full_eq, -1);
    for (int k = 0; k < n_free; ++k) {
        int node = free_nodes[k];
        glob_to_local[2 * node] = 2 * k;
        glob_to_local[2 * node + 1] = 2 * k + 1;
    }

    std::vector<std::vector<std::pair<int, double>>> temp_rows(2 * n_free);
    for (int i = 0; i < full_eq; ++i) {
        if (glob_to_local[i] == -1) continue;
        int local_row = glob_to_local[i];
        for (int jj = full.A.row_ptr[i]; jj < full.A.row_ptr[i + 1]; ++jj) {
            int col = full.A.col_ind[jj];
            if (glob_to_local[col] == -1) continue;
            int local_col = glob_to_local[col];
            temp_rows[local_row].push_back({ local_col, full.A.values[jj] });
        }
    }
    A_red.buildFromSorted(temp_rows);
    rhs_red.resize(2 * n_free);
    for (int i = 0; i < full_eq; ++i)
        if (glob_to_local[i] != -1)
            rhs_red[glob_to_local[i]] = full.rhs[i];
}

int main() {
    try {
        // Неравномерная сетка
        int nx = 31, ny = 31;
        std::vector<double> x_vals(nx), y_vals(ny);
        for (int i = 0; i < nx; ++i) {
            double t = (double)i / (nx - 1);
            x_vals[i] = t * t;   // сгущение у левого края
        }
        for (int j = 0; j < ny; ++j) {
            double t = (double)j / (ny - 1);
            y_vals[j] = t;
        }
        Mesh mesh(x_vals, y_vals);
        double omega = M_PI;
        FEMSystem full_system(mesh.points.size());
        assembleSystem(mesh, omega, lambda_func, chi_func, sigma_func,
            f_s_func, f_c_func, full_system);

        // Исключение граничных узлов
        std::vector<int> free_nodes = getFreeNodes(mesh);
        CSRMatrix A_red;
        std::vector<double> rhs_red;
        reduceSystem(full_system, free_nodes, A_red, rhs_red);

        std::cout << "Размер полной системы: " << full_system.n_eq
            << ", свободных неизвестных: " << A_red.n << std::endl;

        // Прямой метод (ленточный LU)
        auto start = std::chrono::high_resolution_clock::now();
        BandLUSolver direct_solver(A_red);
        std::vector<double> x_direct;
        direct_solver.solve(rhs_red, x_direct);
        auto end = std::chrono::high_resolution_clock::now();
        double time_direct = std::chrono::duration<double>(end - start).count();
        std::cout << "Прямой метод (Band LU): время = " << time_direct << " с" << std::endl;

        // Итерационный метод (ЛОС)
        start = std::chrono::high_resolution_clock::now();
        DiagPreconditioner precond(A_red);
        std::vector<double> x_los;
        int iter = LOS_solve(A_red, rhs_red, x_los, 1e-8, 10000, precond);
        end = std::chrono::high_resolution_clock::now();
        double time_los = std::chrono::duration<double>(end - start).count();
        std::cout << "Итерационный метод (LOS): время = " << time_los << " с, итераций = " << iter << std::endl;

        // Сравнение решений
        double diff_norm = 0.0;
        for (size_t i = 0; i < x_direct.size(); ++i) {
            double d = x_direct[i] - x_los[i];
            diff_norm += d * d;
        }
        diff_norm = sqrt(diff_norm);
        std::cout << "Разница между прямым и итерационным решением: " << diff_norm << std::endl;

        // Запись решения в файл (используем прямое решение)
        std::ofstream out("solution.txt");
        std::vector<double> full_sol(full_system.n_eq, 0.0);
        for (size_t k = 0; k < free_nodes.size(); ++k) {
            int node = free_nodes[k];
            full_sol[2 * node] = x_direct[2 * k];
            full_sol[2 * node + 1] = x_direct[2 * k + 1];
        }
        for (int i = 0; i < full_system.n_nodes; ++i) {
            out << mesh.getPoint(i).x << " " << mesh.getPoint(i).y
                << " " << full_sol[2 * i] << " " << full_sol[2 * i + 1] << "\n";
        }
        out.close();
        std::cout << "Решение сохранено в solution.txt" << std::endl;
    }
    catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}