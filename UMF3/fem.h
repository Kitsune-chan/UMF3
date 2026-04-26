#ifndef FEM_H
#define FEM_H

#include "mesh.h"
#include "csr_matrix.h"
#include <functional>
#include <cmath>

// Тип для функций параметров (зависят от координат)
using ParamFunc = std::function<double(double, double)>;

struct FEMSystem {
    int n_nodes;                // число узлов (исходное)
    int n_eq;                   // 2 * n_nodes (вся система)
    CSRMatrix A;                // полная матрица (размер n_eq)
    std::vector<double> rhs;    // полная правая часть (длина n_eq)

    FEMSystem(int n_nodes_) : n_nodes(n_nodes_), n_eq(2 * n_nodes_) {}
};

// Вычисление градиентов базисных функций на треугольнике
struct Gradients {
    double gx[3], gy[3];
    Gradients(const Point& p0, const Point& p1, const Point& p2, double area) {
        gx[0] = (p1.y - p2.y) / (2.0 * area);
        gy[0] = (p2.x - p1.x) / (2.0 * area);
        gx[1] = (p2.y - p0.y) / (2.0 * area);
        gy[1] = (p0.x - p2.x) / (2.0 * area);
        gx[2] = (p0.y - p1.y) / (2.0 * area);
        gy[2] = (p1.x - p0.x) / (2.0 * area);
    }
};

// Локальные матрицы элемента
struct LocalMatrices {
    double K[3][3], M[3][3], C[3][3];
    LocalMatrices(double lambda, double chi, double sigma, double area, const Gradients& grad) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                K[i][j] = lambda * (grad.gx[i] * grad.gx[j] + grad.gy[i] * grad.gy[j]) * area;
        double m_ij = area / 12.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double delta = (i == j) ? 1.0 : 0.0;
                double val = m_ij + m_ij * delta;   // (1+δ_ij)*area/12
                M[i][j] = chi * val;
                C[i][j] = sigma * val;
            }
        }
    }
};

// Сборка полной системы (без учёта граничных условий)
void assembleSystem(const Mesh& mesh, double omega,
    ParamFunc lambda_func, ParamFunc chi_func, ParamFunc sigma_func,
    ParamFunc f_s_func, ParamFunc f_c_func,
    FEMSystem& system) {
    int n = system.n_nodes;
    int n_eq = system.n_eq;
    // Временные списки для CSR
    std::vector<std::vector<std::pair<int, double>>> temp_rows(n_eq);
    std::vector<double> rhs_full(n_eq, 0.0);
    std::vector<double> Fs(n, 0.0), Fc(n, 0.0);

    for (const auto& tri : mesh.tris) {
        // Параметры в центре тяжести (кусочно-постоянная аппроксимация разрывов)
        double cx = 0.0, cy = 0.0;
        for (int v = 0; v < 3; ++v) {
            const Point& p = mesh.getPoint(tri.nodes[v]);
            cx += p.x; cy += p.y;
        }
        cx /= 3.0; cy /= 3.0;
        double lambda_e = lambda_func(cx, cy);
        double chi_e = chi_func(cx, cy);
        double sigma_e = sigma_func(cx, cy);
        double fs_cent = f_s_func(cx, cy);
        double fc_cent = f_c_func(cx, cy);
        double factor = tri.area / 3.0;   // ∫ψ_i dΩ = area/3

        Gradients grad(mesh.getPoint(tri.nodes[0]),
            mesh.getPoint(tri.nodes[1]),
            mesh.getPoint(tri.nodes[2]),
            tri.area);
        LocalMatrices loc(lambda_e, chi_e, sigma_e, tri.area, grad);

        double loc_fs[3], loc_fc[3];
        for (int v = 0; v < 3; ++v) {
            loc_fs[v] = fs_cent * factor;
            loc_fc[v] = fc_cent * factor;
        }

        int glob[3];
        for (int v = 0; v < 3; ++v) glob[v] = tri.nodes[v];

        for (int a = 0; a < 3; ++a) {
            int row_s = 2 * glob[a];
            int row_c = 2 * glob[a] + 1;
            for (int b = 0; b < 3; ++b) {
                int col_s = 2 * glob[b];
                int col_c = 2 * glob[b] + 1;
                double ss = loc.K[a][b] - omega * omega * loc.M[a][b];
                double sc = -omega * loc.C[a][b];
                double cs = omega * loc.C[a][b];
                double cc = loc.K[a][b] - omega * omega * loc.M[a][b];

                temp_rows[row_s].push_back({ col_s, ss });
                temp_rows[row_s].push_back({ col_c, sc });
                temp_rows[row_c].push_back({ col_s, cs });
                temp_rows[row_c].push_back({ col_c, cc });
            }
            Fs[glob[a]] += loc_fs[a];
            Fc[glob[a]] += loc_fc[a];
        }
    }

    // Сборка CSR
    system.A.buildFromSorted(temp_rows);
    // Объединение правой части
    for (int i = 0; i < n; ++i) {
        rhs_full[2 * i] = Fs[i];
        rhs_full[2 * i + 1] = Fc[i];
    }
    system.rhs = rhs_full;
}

#endif // FEM_H