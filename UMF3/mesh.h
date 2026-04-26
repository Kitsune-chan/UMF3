#ifndef MESH_H
#define MESH_H

#include <vector>

struct Point {
    double x, y, z;
    Point(double x_ = 0.0, double y_ = 0.0, double z_ = 0.0)
        : x(x_), y(y_), z(z_) {}
};

struct Hex {
    int nodes[8];
};

class Mesh {
public:
    int nx, ny, nz;
    std::vector<double> x_vals;
    std::vector<double> y_vals;
    std::vector<double> z_vals;
    std::vector<Point> points;
    std::vector<Hex> hexes;

    Mesh(const std::vector<double>& x_nodes,
        const std::vector<double>& y_nodes,
        const std::vector<double>& z_nodes)
        : nx(static_cast<int>(x_nodes.size())),
          ny(static_cast<int>(y_nodes.size())),
          nz(static_cast<int>(z_nodes.size())),
          x_vals(x_nodes),
          y_vals(y_nodes),
          z_vals(z_nodes) {
        points.resize(nx * ny * nz);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    int idx = nodeIndex(i, j, k);
                    points[idx] = Point(x_vals[i], y_vals[j], z_vals[k]);
                }
            }
        }

        hexes.reserve((nx - 1) * (ny - 1) * (nz - 1));
        for (int k = 0; k < nz - 1; ++k) {
            for (int j = 0; j < ny - 1; ++j) {
                for (int i = 0; i < nx - 1; ++i) {
                    Hex h;
                    h.nodes[0] = nodeIndex(i, j, k);
                    h.nodes[1] = nodeIndex(i + 1, j, k);
                    h.nodes[2] = nodeIndex(i + 1, j + 1, k);
                    h.nodes[3] = nodeIndex(i, j + 1, k);
                    h.nodes[4] = nodeIndex(i, j, k + 1);
                    h.nodes[5] = nodeIndex(i + 1, j, k + 1);
                    h.nodes[6] = nodeIndex(i + 1, j + 1, k + 1);
                    h.nodes[7] = nodeIndex(i, j + 1, k + 1);
                    hexes.push_back(h);
                }
            }
        }
    }

    int nodeIndex(int i, int j, int k) const {
        return k * nx * ny + j * nx + i;
    }

    const Point& getPoint(int node) const { return points[node]; }
};

#endif // MESH_H
