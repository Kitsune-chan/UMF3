#ifndef BAND_LU_H
#define BAND_LU_H

#include "csr_matrix.h"
#include <vector>
#include <cmath>
#include <iostream>

class BandLUSolver {
    int n;              // размер матрицы
    int mb;             // полуширина
    std::vector<double> lu; // ленточное хранение (формула LU)
    // Реализуем разложение без выбора ведущего (для МКЭ-матриц с диагональным преобладанием)

public:
    BandLUSolver(const CSRMatrix& A) {
        auto banded = A.toBanded();
        n = banded.n;
        mb = banded.mb;
        lu = banded.data;            // копируем
        int bw = 2 * mb + 1;

        // LU-разложение (Gaussian elimination, banded)
        for (int i = 0; i < n; ++i) {
            int row_start = i * bw;
            // Диагональный элемент
            int diag_idx = row_start + mb;
            if (fabs(lu[diag_idx]) < 1e-14) {
                std::cerr << "Zero pivot at i=" << i << std::endl;
                break;
            }
            // Обновление нижестоящих строк (только в пределах ленты)
            for (int j = i + 1; j < std::min(n, i + mb + 1); ++j) {
                int row_j = j * bw;
                int col_diff = j - i;  // положительное
                int l_idx = row_j + (mb - col_diff);  // положение элемента L (в нижней части)
                double factor = lu[l_idx] / lu[diag_idx];
                lu[l_idx] = factor;
                // Вычитаем из строки j, начиная с диагонали
                for (int k = i; k < std::min(n, i + mb + 1); ++k) {
                    int col_diff_k = k - i;
                    int a_ik_idx = row_start + mb + col_diff_k;
                    int a_jk_idx = row_j + mb + (k - j);
                    if (a_jk_idx >= row_j && a_jk_idx < row_j + bw)
                        lu[a_jk_idx] -= factor * lu[a_ik_idx];
                }
            }
        }
    }

    // Решение системы: A * x = b
    void solve(const std::vector<double>& b, std::vector<double>& x) const {
        int bw = 2 * mb + 1;
        x = b;
        // Прямой ход (Ly = b)
        for (int i = 0; i < n; ++i) {
            int row_i = i * bw;
            double sum = 0.0;
            for (int j = std::max(0, i - mb); j < i; ++j) {
                int col_diff = i - j;
                int l_ij_idx = row_i + (mb - col_diff);
                sum += lu[l_ij_idx] * x[j];
            }
            x[i] = (x[i] - sum) / lu[row_i + mb];
        }
        // Обратный ход (Ux = y)
        for (int i = n - 1; i >= 0; --i) {
            int row_i = i * bw;
            double sum = 0.0;
            for (int j = i + 1; j < std::min(n, i + mb + 1); ++j) {
                int col_diff = j - i;
                int u_ij_idx = row_i + mb + col_diff;
                sum += lu[u_ij_idx] * x[j];
            }
            x[i] = x[i] - sum;
        }
    }
};

#endif // BAND_LU_H