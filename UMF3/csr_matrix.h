#ifndef CSR_MATRIX_H
#define CSR_MATRIX_H

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

struct CSRMatrix {
    int n;
    std::vector<int> row_ptr;
    std::vector<int> col_ind;
    std::vector<double> values;

    CSRMatrix() : n(0) {}
    CSRMatrix(int n_) : n(n_), row_ptr(n_ + 1, 0) {}

    void buildFromSorted(const std::vector<std::vector<std::pair<int, double>>>& temp_rows) {
        n = static_cast<int>(temp_rows.size());
        row_ptr.assign(n + 1, 0);

        std::vector<std::vector<std::pair<int, double>>> compressed(n);
        for (int i = 0; i < n; ++i) {
            auto row = temp_rows[i];
            std::sort(row.begin(), row.end(),
                [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                    return a.first < b.first;
                });

            for (size_t k = 0; k < row.size(); ++k) {
                int col = row[k].first;
                double val = row[k].second;
                while (k + 1 < row.size() && row[k + 1].first == col) {
                    val += row[k + 1].second;
                    ++k;
                }
                if (std::abs(val) > 1e-30)
                    compressed[i].push_back({ col, val });
            }
            row_ptr[i + 1] = row_ptr[i] + static_cast<int>(compressed[i].size());
        }

        col_ind.resize(row_ptr[n]);
        values.resize(row_ptr[n]);
        for (int i = 0; i < n; ++i) {
            int pos = row_ptr[i];
            for (const auto& item : compressed[i]) {
                col_ind[pos] = item.first;
                values[pos] = item.second;
                ++pos;
            }
        }
    }

    void matVec(const std::vector<double>& x, std::vector<double>& y) const {
        y.assign(n, 0.0);
        for (int i = 0; i < n; ++i) {
            double sum = 0.0;
            for (int j = row_ptr[i]; j < row_ptr[i + 1]; ++j)
                sum += values[j] * x[col_ind[j]];
            y[i] = sum;
        }
    }

    double get(int i, int j) const {
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
            if (col_ind[k] == j)
                return values[k];
        }
        return 0.0;
    }

    struct BandMatrix {
        int n;
        int mb;
        std::vector<double> data;
        BandMatrix() : n(0), mb(0) {}
    };

    BandMatrix toBanded() const {
        BandMatrix bm;
        bm.n = n;
        int max_dist = 0;
        for (int i = 0; i < n; ++i) {
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                int dist = std::abs(i - col_ind[k]);
                if (dist > max_dist)
                    max_dist = dist;
            }
        }

        bm.mb = max_dist;
        int bw = 2 * bm.mb + 1;
        bm.data.assign(n * bw, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                int j = col_ind[k];
                bm.data[bw * i + (j - i + bm.mb)] += values[k];
            }
        }
        return bm;
    }
};

#endif // CSR_MATRIX_H
