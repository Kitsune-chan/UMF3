#ifndef FEM_H
#define FEM_H

#include "mesh.h"
#include "csr_matrix.h"
#include <cmath>
#include <functional>

using ParamFunc = std::function<double(double, double, double)>;

struct FEMSystem {
    int n_nodes;
    int n_eq;
    CSRMatrix A;
    std::vector<double> rhs;

    explicit FEMSystem(int n_nodes_) : n_nodes(n_nodes_), n_eq(2 * n_nodes_) {}
};

struct LocalMatrices {
    double K[8][8]{};
    double M[8][8]{};
    double C[8][8]{};
};

inline void trilinearBasis(double xi, double eta, double zeta,
    double phi[8], double dxi[8], double deta[8], double dzeta[8]) {
    const double sx[8] = { -1, 1, 1, -1, -1, 1, 1, -1 };
    const double sy[8] = { -1, -1, 1, 1, -1, -1, 1, 1 };
    const double sz[8] = { -1, -1, -1, -1, 1, 1, 1, 1 };

    for (int i = 0; i < 8; ++i) {
        double ax = 1.0 + sx[i] * xi;
        double ay = 1.0 + sy[i] * eta;
        double az = 1.0 + sz[i] * zeta;
        phi[i] = 0.125 * ax * ay * az;
        dxi[i] = 0.125 * sx[i] * ay * az;
        deta[i] = 0.125 * sy[i] * ax * az;
        dzeta[i] = 0.125 * sz[i] * ax * ay;
    }
}

inline double det3(const double J[3][3]) {
    return J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
        - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
        + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
}

inline void mapPoint(const Mesh& mesh, const Hex& hex,
    const double phi[8], const double dxi[8], const double deta[8], const double dzeta[8],
    double& x, double& y, double& z, double& detJ,
    double dphidx[8], double dphidy[8], double dphidz[8]) {
    x = 0.0;
    y = 0.0;
    z = 0.0;
    double J[3][3]{};

    for (int i = 0; i < 8; ++i) {
        const Point& p = mesh.getPoint(hex.nodes[i]);
        x += phi[i] * p.x;
        y += phi[i] * p.y;
        z += phi[i] * p.z;

        J[0][0] += dxi[i] * p.x;
        J[0][1] += deta[i] * p.x;
        J[0][2] += dzeta[i] * p.x;
        J[1][0] += dxi[i] * p.y;
        J[1][1] += deta[i] * p.y;
        J[1][2] += dzeta[i] * p.y;
        J[2][0] += dxi[i] * p.z;
        J[2][1] += deta[i] * p.z;
        J[2][2] += dzeta[i] * p.z;
    }

    detJ = det3(J);
    double inv[3][3];
    inv[0][0] = (J[1][1] * J[2][2] - J[1][2] * J[2][1]) / detJ;
    inv[0][1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) / detJ;
    inv[0][2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) / detJ;
    inv[1][0] = (J[1][2] * J[2][0] - J[1][0] * J[2][2]) / detJ;
    inv[1][1] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) / detJ;
    inv[1][2] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) / detJ;
    inv[2][0] = (J[1][0] * J[2][1] - J[1][1] * J[2][0]) / detJ;
    inv[2][1] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) / detJ;
    inv[2][2] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) / detJ;

    for (int i = 0; i < 8; ++i) {
        dphidx[i] = inv[0][0] * dxi[i] + inv[1][0] * deta[i] + inv[2][0] * dzeta[i];
        dphidy[i] = inv[0][1] * dxi[i] + inv[1][1] * deta[i] + inv[2][1] * dzeta[i];
        dphidz[i] = inv[0][2] * dxi[i] + inv[1][2] * deta[i] + inv[2][2] * dzeta[i];
    }
    detJ = std::abs(detJ);
}

inline LocalMatrices buildLocalMatrices(const Mesh& mesh, const Hex& hex,
    ParamFunc lambda_func, ParamFunc chi_func, ParamFunc sigma_func) {
    LocalMatrices loc;
    constexpr double gp[2] = { -0.57735026918962576451, 0.57735026918962576451 };

    for (double xi : gp) {
        for (double eta : gp) {
            for (double zeta : gp) {
                double phi[8], dxi[8], deta[8], dzeta[8];
                double dphidx[8], dphidy[8], dphidz[8];
                double x, y, z, detJ;
                trilinearBasis(xi, eta, zeta, phi, dxi, deta, dzeta);
                mapPoint(mesh, hex, phi, dxi, deta, dzeta, x, y, z, detJ, dphidx, dphidy, dphidz);

                double lambda = lambda_func(x, y, z);
                double chi = chi_func(x, y, z);
                double sigma = sigma_func(x, y, z);

                for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                        loc.K[i][j] += lambda * (dphidx[i] * dphidx[j]
                            + dphidy[i] * dphidy[j] + dphidz[i] * dphidz[j]) * detJ;
                        loc.M[i][j] += chi * phi[i] * phi[j] * detJ;
                        loc.C[i][j] += sigma * phi[i] * phi[j] * detJ;
                    }
                }
            }
        }
    }
    return loc;
}

inline void assembleSystem(const Mesh& mesh, double omega,
    ParamFunc lambda_func, ParamFunc chi_func, ParamFunc sigma_func,
    ParamFunc f_s_func, ParamFunc f_c_func,
    FEMSystem& system) {
    int n = system.n_nodes;
    int n_eq = system.n_eq;
    std::vector<std::vector<std::pair<int, double>>> temp_rows(n_eq);
    std::vector<double> rhs_full(n_eq, 0.0);
    std::vector<double> Fs(n, 0.0), Fc(n, 0.0);
    constexpr double gp[2] = { -0.57735026918962576451, 0.57735026918962576451 };

    for (const auto& hex : mesh.hexes) {
        LocalMatrices loc = buildLocalMatrices(mesh, hex, lambda_func, chi_func, sigma_func);
        double loc_fs[8]{};
        double loc_fc[8]{};

        for (double xi : gp) {
            for (double eta : gp) {
                for (double zeta : gp) {
                    double phi[8], dxi[8], deta[8], dzeta[8];
                    double dphidx[8], dphidy[8], dphidz[8];
                    double x, y, z, detJ;
                    trilinearBasis(xi, eta, zeta, phi, dxi, deta, dzeta);
                    mapPoint(mesh, hex, phi, dxi, deta, dzeta, x, y, z, detJ, dphidx, dphidy, dphidz);

                    double fs = f_s_func(x, y, z);
                    double fc = f_c_func(x, y, z);
                    for (int i = 0; i < 8; ++i) {
                        loc_fs[i] += fs * phi[i] * detJ;
                        loc_fc[i] += fc * phi[i] * detJ;
                    }
                }
            }
        }

        int glob[8];
        for (int i = 0; i < 8; ++i)
            glob[i] = hex.nodes[i];

        for (int a = 0; a < 8; ++a) {
            int row_s = 2 * glob[a];
            int row_c = 2 * glob[a] + 1;
            for (int b = 0; b < 8; ++b) {
                int col_s = 2 * glob[b];
                int col_c = 2 * glob[b] + 1;
                double p = loc.K[a][b] - omega * omega * loc.M[a][b];
                double c = omega * loc.C[a][b];

                temp_rows[row_s].push_back({ col_s, p });
                temp_rows[row_s].push_back({ col_c, -c });
                temp_rows[row_c].push_back({ col_s, c });
                temp_rows[row_c].push_back({ col_c, p });
            }
            Fs[glob[a]] += loc_fs[a];
            Fc[glob[a]] += loc_fc[a];
        }
    }

    system.A.buildFromSorted(temp_rows);
    for (int i = 0; i < n; ++i) {
        rhs_full[2 * i] = Fs[i];
        rhs_full[2 * i + 1] = Fc[i];
    }
    system.rhs = rhs_full;
}

#endif // FEM_H
