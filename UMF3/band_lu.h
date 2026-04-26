#ifndef BAND_LU_H
#define BAND_LU_H

#include "csr_matrix.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

class BandLUSolver {
    int n;
    int mb;
    std::vector<double> lu;

public:
    explicit BandLUSolver(const CSRMatrix& A) {
        auto banded = A.toBanded();
        n = banded.n;
        mb = banded.mb;
        lu = banded.data;
        int bw = 2 * mb + 1;

        for (int i = 0; i < n; ++i) {
            int row_i = i * bw;
            double pivot = lu[row_i + mb];
            if (std::abs(pivot) < 1e-14)
                throw std::runtime_error("Zero pivot in band LU");

            int j_end = std::min(n, i + mb + 1);
            for (int j = i + 1; j < j_end; ++j) {
                int row_j = j * bw;
                int l_idx = row_j + (mb - (j - i));
                double factor = lu[l_idx] / pivot;
                lu[l_idx] = factor;

                int k_end = std::min(n, i + mb + 1);
                for (int k = i + 1; k < k_end; ++k) {
                    int a_jk_idx = row_j + mb + (k - j);
                    if (a_jk_idx >= row_j && a_jk_idx < row_j + bw)
                        lu[a_jk_idx] -= factor * lu[row_i + mb + (k - i)];
                }
            }
        }
    }

    void solve(const std::vector<double>& b, std::vector<double>& x) const {
        int bw = 2 * mb + 1;
        std::vector<double> y = b;

        for (int i = 0; i < n; ++i) {
            int row_i = i * bw;
            double sum = 0.0;
            for (int j = std::max(0, i - mb); j < i; ++j) {
                int idx = row_i + mb - (i - j);
                sum += lu[idx] * y[j];
            }
            y[i] -= sum;
        }

        x = y;
        for (int i = n - 1; i >= 0; --i) {
            int row_i = i * bw;
            double sum = 0.0;
            for (int j = i + 1; j < std::min(n, i + mb + 1); ++j) {
                int idx = row_i + mb + (j - i);
                sum += lu[idx] * x[j];
            }
            x[i] = (x[i] - sum) / lu[row_i + mb];
        }
    }
};

#endif // BAND_LU_H
