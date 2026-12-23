#include <iostream>
#include <vector>
#include <stdexcept>

struct Tensor {
    std::size_t rows;
    std::size_t cols;
    std::vector<double> data;

    Tensor(size_t num_rows, size_t num_col) {
        this->rows = num_rows;
        this->cols = num_col;
        this->data = std::vector<double>(num_col*num_rows, 0.0);
    }

    double& at(int row, int col) {
        return data[(row*this->cols)+col];
    }

    double at(int row, int col) const {
        return data[(row*cols)+col];
    }

    void print() const {
        for (std::size_t i=0; i<this->rows; i++) {
            for (std::size_t j=0; j<this->cols; j++) {
                std::cout << at(i, j) << " ";
            }
            std::cout << "\n";
        }
    }
};

Tensor operator+(const Tensor& t1, const Tensor& t2) {
    if (t1.cols != t2.cols || t1.rows != t2.rows) throw std::invalid_argument("attempted to add to tensors of different sizes");

    Tensor t(t1.rows, t1.cols);

    for (std::size_t i=0; i<t1.data.size(); i++) {
        t.data[i] = t1.data[i] + t2.data[i];
    }

    return t;
}

Tensor matmul(const Tensor& t1, const Tensor& t2) {
    if (t1.cols != t2.rows) throw std::invalid_argument("Attempted matrix multiplication with incompatible matrices");

    Tensor out(t1.rows, t2.cols);

    for (std::size_t row=0; row<t1.rows; row++) {
        for (std::size_t k=0; k<t1.cols; k++) {
            const double scale = t1.at(row, k);
            for (std::size_t col = 0; col < t2.cols; col++) {
                out.at(row, col) +=  scale * t2.at(k, col);
            }
        }
    }

    return out;
}

int main() {
    Tensor t1(2, 3);
    Tensor t2(3, 2);

    t1.at(0, 0) = 1;
    t1.at(0, 1) = 2;
    t1.at(0, 2) = 3;
    t1.at(1, 0) = 4;
    t1.at(1, 1) = 5;
    t1.at(1, 2) = 6;

    t2.at(0, 0) = 7;
    t2.at(0, 1) = 8;
    t2.at(1, 0) = 9;
    t2.at(1, 1) = 10;
    t2.at(2, 0) = 11;
    t2.at(2, 1) = 12;
   
    Tensor t = matmul(t1, t2);

    t.print();

    return 0;
}