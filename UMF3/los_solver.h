#ifndef LOS_SOLVER_H
#define LOS_SOLVER_H

#include "csr_matrix.h"
#include <vector>
#include <cmath>
#include <iostream>

class DiagPreconditioner {
    std::vector<double> inv_diag;
public:
    DiagPreconditioner(const CSRMatrix& A) {
        inv_diag.resize(A.n);
        for (int i = 0; i < A.n; ++i) {
            double d = A.get(i, i);
            inv_diag[i] = (fabs(d) > 1e-15) ? 1.0 / d : 1.0;
        }
    }
    void solve(const std::vector<double>& r, std::vector<double>& z) const {
        z.resize(r.size());
        for (size_t i = 0; i < r.size(); ++i) z[i] = inv_diag[i] * r[i];
    }
};

// ЛОС для несимметричной матрицы (алгоритм из методички)
int LOS_solve(const CSRMatrix& A, const std::vector<double>& F,
    std::vector<double>& x, double tol, int max_iter,
    const DiagPreconditioner& precond,
    bool verbose = true,
    double* final_relative_residual = nullptr) {
    int n = A.n;
    x.assign(n, 0.0);
    std::vector<double> r(n), z(n), p(n), Ap(n), r_new(n), z_new(n), p_new(n), Ar(n);

    // r0 = F - A*x0
    A.matVec(x, r);
    for (int i = 0; i < n; ++i) r[i] = F[i] - r[i];

    double normF = 0.0;
    for (int i = 0; i < n; ++i) normF += F[i] * F[i];
    normF = sqrt(normF);
    if (normF < 1e-12) normF = 1.0;

    precond.solve(r, z);
    p = z;
    A.matVec(p, Ap);

    int iter = 0;
    double norm_r = 0.0;
    for (; iter < max_iter; ++iter) {
        double rAp = 0.0, ApAp = 0.0;
        for (int i = 0; i < n; ++i) {
            rAp += Ap[i] * r[i];
            ApAp += Ap[i] * Ap[i];
        }
        if (ApAp < 1e-30) break;
        double alpha = rAp / ApAp;

        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r_new[i] = r[i] - alpha * Ap[i];
        }

        norm_r = 0.0;
        for (int i = 0; i < n; ++i) norm_r += r_new[i] * r_new[i];
        norm_r = sqrt(norm_r);
        if (norm_r / normF < tol) break;

        A.matVec(r_new, Ar);
        double ApAr = 0.0;
        for (int i = 0; i < n; ++i) ApAr += Ap[i] * Ar[i];
        double beta = -ApAr / ApAp;

        precond.solve(r_new, z_new);
        for (int i = 0; i < n; ++i) p_new[i] = z_new[i] + beta * p[i];

        // Обновляем Ap = A * p_new = A*z_new + beta * Ap
        std::vector<double> Az(n);
        A.matVec(z_new, Az);
        for (int i = 0; i < n; ++i) Ap[i] = Az[i] + beta * Ap[i];

        r.swap(r_new);
        p.swap(p_new);
    }
    if (final_relative_residual)
        *final_relative_residual = norm_r / normF;
    if (verbose)
        std::cout << "LOS: " << iter << " iterations, final residual = " << norm_r / normF << std::endl;
    return iter;
}

#endif // LOS_SOLVER_H
