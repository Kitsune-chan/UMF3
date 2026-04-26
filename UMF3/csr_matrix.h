#ifndef CSR_MATRIX_H
#define CSR_MATRIX_H

#include <vector>
#include <algorithm>
#include <cassert>
#include <iostream>

struct CSRMatrix {
    int n;                         // размер
    std::vector<int> row_ptr;      // начало строк (размер n+1)
    std::vector<int> col_ind;      // номера столбцов
    std::vector<double> values;    // значения

    CSRMatrix() : n(0) {}
    CSRMatrix(int n_) : n(n_), row_ptr(n_ + 1, 0) {}

    // Построить из временных списков temp_rows[i] = список пар (столбец, значение)
    // Вызывать нужно после того, как все вклады собраны (с возможными дублями)
    void buildFromSorted(const std::vector<std::vector<std::pair<int, double>>>& temp_rows) {
        n = temp_rows.size();
        row_ptr.assign(n + 1, 0);
        for (int i = 0; i < n; ++i)
            row_ptr[i + 1] = temp_rows[i].size();
        for (int i = 0; i < n; ++i)
            row_ptr[i + 1] += row_ptr[i];
        int nnz = row_ptr[n];
        col_ind.resize(nnz);
        values.resize(nnz);
        std::vector<int> cur = row_ptr;
        for (int i = 0; i < n; ++i) {
            auto row = temp_rows[i];
            std::sort(row.begin(), row.end(),
                [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                    return a.first < b.first;
                });
            // Суммируем совпадающие столбцы
            for (size_t k = 0; k < row.size(); ++k) {
                int col = row[k].first;
                double val = row[k].second;
                while (k + 1 < row.size() && row[k + 1].first == col) {
                    val += row[k + 1].second;
                    ++k;
                }
                int pos = cur[i]++;
                col_ind[pos] = col;
                values[pos] = val;
            }
        }
    }

    // Умножение матрицы на вектор y = A * x
    void matVec(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = row_ptr[i]; j < row_ptr[i + 1]; ++j)
                sum += values[j] * x[col_ind[j]];
            y[i] = sum;
        }
    }

    // Получить элемент (i,j) – для отладки
    double get(int i, int j) const {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
            if (col_ind[k] == j) return values[k];
        return 0.0;
    }

    // Преобразование в ленточный формат (banded)
    // Для несимметричной матрицы требуется хранить все диагонали.
    // Определяем полуширину mb = max(|i-j| для ненулевых элементов)
    // Затем создаём массив размера n * (2*mb+1) в формате band storage (row-major).
    struct BandMatrix {
        int n;               // размер
        int mb;              // полуширина (число диагоналей выше/ниже главной)
        std::vector<double> data;  // data[(i)*(2*mb+1) + (j-i+mb)]
        BandMatrix() : n(0), mb(0) {}
    };

    BandMatrix toBanded() const {
        BandMatrix bm;
        bm.n = n;
        // Найдём максимальное расстояние |i-j|
        int max_dist = 0;
        for (int i = 0; i < n; ++i) {
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                int j = col_ind[k];
                int dist = std::abs(i - j);
                if (dist > max_dist) max_dist = dist;
            }
        }
        bm.mb = max_dist;
        int bw = 2 * bm.mb + 1;
        bm.data.assign(n * bw, 0.0);
        // Заполнение
        for (int i = 0; i < n; ++i) {
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                int j = col_ind[k];
                int idx = bw * i + (j - i + bm.mb);
                bm.data[idx] += values[k];
            }
        }
        return bm;
    }
};

#endif // CSR_MATRIX_H