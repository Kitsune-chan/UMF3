#ifndef MESH_H
#define MESH_H

#include <vector>
#include <cmath>

struct Point {
    double x, y;
    Point(double x_ = 0, double y_ = 0) : x(x_), y(y_) {}
};

struct Triangle {
    int nodes[3];   // глобальные номера вершин
    double area;    // площадь
};

class Mesh {
public:
    int nx, ny;                     // количество узлов по x и y
    std::vector<double> x_vals;     // координаты по x (размер nx)
    std::vector<double> y_vals;     // координаты по y (размер ny)
    std::vector<Point> points;      // все узлы в порядке (j*nx + i)
    std::vector<Triangle> tris;     // треугольники

    // Конструктор: передаём векторы координат узлов (неравномерные)
    Mesh(const std::vector<double>& x_nodes,
        const std::vector<double>& y_nodes)
        : nx(x_nodes.size()), ny(y_nodes.size()),
        x_vals(x_nodes), y_vals(y_nodes) {
        // Генерация точек
        points.resize(nx * ny);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                int idx = j * nx + i;
                points[idx].x = x_vals[i];
                points[idx].y = y_vals[j];
            }
        // Разбиение на два треугольника в каждой ячейке
        for (int j = 0; j < ny - 1; ++j) {
            for (int i = 0; i < nx - 1; ++i) {
                int idx0 = j * nx + i;         // нижний левый
                int idx1 = j * nx + (i + 1);   // нижний правый
                int idx2 = (j + 1) * nx + i;   // верхний левый
                int idx3 = (j + 1) * nx + (i + 1); // верхний правый

                Triangle t1;
                t1.nodes[0] = idx0; t1.nodes[1] = idx1; t1.nodes[2] = idx2;
                Triangle t2;
                t2.nodes[0] = idx1; t2.nodes[1] = idx3; t2.nodes[2] = idx2;

                auto area = [&](const Triangle& t) {
                    const Point& a = points[t.nodes[0]];
                    const Point& b = points[t.nodes[1]];
                    const Point& c = points[t.nodes[2]];
                    return 0.5 * std::abs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
                    };
                t1.area = area(t1);
                t2.area = area(t2);
                tris.push_back(t1);
                tris.push_back(t2);
            }
        }
    }

    const Point& getPoint(int node) const { return points[node]; }
};

#endif // MESH_H