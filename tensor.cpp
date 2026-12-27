#include <iostream>
#include <vector>
#include <unordered_set>
#include <stdexcept>
#include <memory>
#include <functional>
#include <cmath>
#include <set>
#include <string>
#include <fstream>
#include <iterator>
#include <algorithm>
#include <cctype>
#include <random>

enum class Operator { NONE, ADD, MATMUL, CROSS_ENTROPY };

struct TensorNode {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> data;
    std::vector<double> grads;
    std::vector<std::shared_ptr<TensorNode>> inputs = {};
    Operator op = Operator::NONE;
    std::vector<double> probs = {};
    std::vector<std::size_t> targets = {};
    
    double& data_at(std::size_t row, std::size_t col) {
        return this->data[(row*this->cols)+col];
    }

    double data_at(std::size_t row, std::size_t col) const {
        return data[(row*cols)+col];
    }

    double& grad_at(std::size_t row, std::size_t col) {
        return this->grads[(row*this->cols)+col];
    }

    double grad_at(std::size_t row, std::size_t col) const {
        return grads[(row*cols)+col];
    }
};

struct Tensor {
    std::shared_ptr<TensorNode> node;

    Tensor(std::size_t num_rows, std::size_t num_cols) 
    : node(std::make_shared<TensorNode>(num_rows, num_cols, std::vector<double>(num_cols*num_rows), std::vector<double>(num_cols*num_rows))) {}

    double& data_at(std::size_t row, std::size_t col) {
        return this->node->data_at(row, col);
    }

    double data_at(std::size_t row, std::size_t col) const {
        return node->data_at(row, col);
    }

    double& grad_at(std::size_t row, std::size_t col) {
        return this->node->grad_at(row, col);
    }

    double grad_at(std::size_t row, std::size_t col) const {
        return node->grad_at(row, col);
    }

    void print_data() const {
        for (std::size_t i=0; i<this->node->rows; i++) {
            for (std::size_t j=0; j<this->node->cols; j++) {
                std::cout << data_at(i, j) << " ";
            }
            std::cout << "\n";
        }
    }


    void print_grad() const {
        for (std::size_t i=0; i<this->node->rows; i++) {
            for (std::size_t j=0; j<this->node->cols; j++) {
                std::cout << grad_at(i, j) << " ";
            }
            std::cout << "\n";
        }
    }
};

Tensor operator+(const Tensor& t1, const Tensor& t2) {
    if (t1.node->cols != t2.node->cols || t1.node->rows != t2.node->rows) throw std::invalid_argument("operator+: attempted to add two tensors of different sizes");

    Tensor t(t1.node->rows, t1.node->cols);

    for (std::size_t i=0; i<t1.node->data.size(); i++) {
        t.node->data[i] = t1.node->data[i] + t2.node->data[i];
    }

    t.node->inputs.push_back(t1.node);
    t.node->inputs.push_back(t2.node);
    t.node->op = Operator::ADD;

    return t;
}

Tensor matmul(const Tensor& t1, const Tensor& t2) {
    if (t1.node->cols != t2.node->rows) throw std::invalid_argument("matmul: Attempted matrix multiplication with incompatible matrices");

    Tensor out(t1.node->rows, t2.node->cols);

    for (std::size_t row=0; row<t1.node->rows; row++) {
        for (std::size_t k=0; k<t1.node->cols; k++) {
            const double scale = t1.data_at(row, k);
            for (std::size_t col = 0; col < t2.node->cols; col++) {
                out.data_at(row, col) +=  scale * t2.data_at(k, col);
            }
        }
    }

    out.node->inputs.push_back(t1.node);
    out.node->inputs.push_back(t2.node);
    out.node->op = Operator::MATMUL;

    return out;
}

void backward_step(const TensorNode& node) {
    switch (node.op) {
        case Operator::ADD: {
            const std::shared_ptr<TensorNode>& t1 = node.inputs[0];
            const std::shared_ptr<TensorNode>& t2 = node.inputs[1];
            for (std::size_t i=0; i<node.grads.size(); i++) {
                t1->grads[i] += node.grads[i];
                t2->grads[i] += node.grads[i];
            } 
            break;
        }
        case Operator::MATMUL: {
            const std::shared_ptr<TensorNode>& t1 = node.inputs[0];
            const std::shared_ptr<TensorNode>& t2 = node.inputs[1];

            for (std::size_t row=0; row<t1->rows; row++) {
                for (std::size_t col_a=0; col_a<t1->cols; col_a++) {
                    for (std::size_t col_b=0; col_b<t2->cols; col_b++) {
                        t1->grads[(row*t1->cols)+col_a] += 
                            t2->data[(col_a*t2->cols)+col_b]*node.grads[(row*node.cols)+col_b];
                        t2->grads[(col_a*t2->cols)+col_b] += 
                            t1->data[(row*t1->cols)+col_a]*node.grads[(row*node.cols)+col_b];
                    }
                }
            }

            break;
        }
        case Operator::CROSS_ENTROPY: {
            TensorNode& scores = *node.inputs[0];

            for (std::size_t row = 0; row < scores.rows; row++) {
                for (std::size_t col = 0; col < scores.cols; col++) {
                    const double said = node.probs[row * scores.cols + col];
                    const double wanted = (col==node.targets[row]) ? 1 : 0;

                    scores.grad_at(row, col) += ((said-wanted)/scores.rows)*node.grads[0];
                }
            }
            break;
        }
        case Operator::NONE:
            break;
    }
}


void make_node_list(TensorNode *node, std::vector<TensorNode*> &order, std::unordered_set<TensorNode*> &visited) {
    if (visited.find(node) != visited.end()) {
        return;
    }

    visited.insert(node);

    for (const auto& n : node->inputs) {
        make_node_list(n.get(), order, visited);
    }

    order.push_back(node);
}

void backward(const Tensor& output) {
    if (output.node->cols!=1 || output.node->rows!=1) throw std::invalid_argument("backward: Output tensor must be 1x1");

    output.node->grad_at(0, 0) = 1;

    std::vector<TensorNode*> nodes_vec;
    std::unordered_set<TensorNode*> visited_nodes;

    make_node_list(output.node.get(), nodes_vec, visited_nodes);
    int num_nodes = nodes_vec.size();

    for (int i=(num_nodes-1); i>=0; i--) {
        backward_step(*(nodes_vec[i]));
    }
}

double max_grad_error(Tensor& param, const std::function<double()>& loss) {
    const double h = 1e-5;
    double worst = 0.0;

    for (std::size_t i = 0; i < param.node->data.size(); i++) {
        const double original = param.node->data[i];

        param.node->data[i] = original + h;
        const double loss_up = loss();

        param.node->data[i] = original - h;
        const double loss_down = loss();

        param.node->data[i] = original;

        const double measured = (loss_up - loss_down) / (2.0 * h);
        worst = std::max(worst, std::abs(measured - param.node->grads[i]));
    }

    return worst;
}

Tensor softmax(const Tensor& scores) {
    Tensor probs(scores.node->rows, scores.node->cols);

    for (std::size_t row=0; row<scores.node->rows; row++) {
        double total = 0;
        double row_max = scores.data_at(row, 0);

        for (std::size_t col=0; col<scores.node->cols; col++) {
            row_max = std::max(row_max, scores.data_at(row, col));
        }

        for (std::size_t col=0; col<scores.node->cols; col++) {
            const double exp_score = std::exp(scores.data_at(row, col)-row_max);
            probs.data_at(row, col) = exp_score;
            total += exp_score;
        }

        for (std::size_t col=0; col<scores.node->cols; col++) {
            probs.data_at(row, col) /= total;
        }
    }

    return probs;
}

Tensor cross_entropy(const Tensor& scores, const std::vector<std::size_t>& targets) {
    if (targets.size() != scores.node->rows) throw std::invalid_argument("cross_entropy: target size does not match num rows in scores");
    
    Tensor probs = softmax(scores);

    double sum_ln = 0;
    for (std::size_t row=0; row<scores.node->rows; row++) {
        if (targets[row] >= scores.node->cols) throw std::invalid_argument("cross_entropy: bad targets key given.");
        sum_ln += -std::log(probs.data_at(row, targets[row]));
    }

    Tensor T(1, 1);
    T.node->data = {sum_ln/targets.size()};
    T.node->op = Operator::CROSS_ENTROPY;
    T.node->inputs = {scores.node};
    T.node->probs = probs.node->data;
    T.node->targets = targets;
    return T;
}

std::string make_vocab(const std::string& text) {
    std::set<char> individual_letters(text.begin(), text.end());
    return std::string(individual_letters.begin(), individual_letters.end());
}

std::vector<std::size_t> encode(const std::string& text, const std::string& vocab) {
    std::vector<std::size_t> ids;
    ids.reserve(text.size());
    for (char c : text) {
        const std::size_t idx = vocab.find(c);
        if (idx==std::string::npos) throw std::invalid_argument(std::string("encode: not in vocab: ") + c);
        ids.push_back(idx);
    }
    return ids;
}

Tensor one_hot(const std::vector<std::size_t>& ids, const std::size_t size_vocab) {
    Tensor input(ids.size(), size_vocab);

    for (std::size_t row=0; row<ids.size(); row++) {
        if (ids[row]>=size_vocab) throw std::invalid_argument("one_hot: id not registered in vocab.");
        input.data_at(row, ids[row]) = 1;
    }
    return input;
}

std::string to_lowercase(std::string text) {
    for (char& c : text) {
        c = std::tolower(static_cast<unsigned char>(c));
    }
    return text;
}

std::size_t sample(const Tensor& probs, std::mt19937& rng) {
    if (probs.node->rows != 1) throw std::invalid_argument("sample: probability tensor must be of a single row.");
    
    std::discrete_distribution<std::size_t> dice(probs.node->data.begin(), probs.node->data.end());

    return dice(rng);
}

int main() {
    std::ifstream file("input.txt");
    if (!file) {
        std::cout << "could not open input.txt, is it next to tensor.cpp?\n";
        return 1;
    }
    const std::string raw((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    const std::string text = to_lowercase(raw);
    const std::string vocab = make_vocab(text);
    const std::vector<std::size_t> ids = encode(text, vocab);
    std::cout << text.size() << " characters, " << vocab.size() << " different ones\n";

    const std::vector<std::size_t> inputs(ids.begin(), ids.end() - 1);
    const std::vector<std::size_t> targets(ids.begin() + 1, ids.end());
    const double learning_rate = 100.0;

    const Tensor x = one_hot(inputs, vocab.size());
    Tensor W(vocab.size(), vocab.size());

    for (int step = 0; step <= 200; step++) {
        Tensor loss = cross_entropy(matmul(x, W), targets);
        backward(loss);

        if (step % 20 == 0) {
            std::cout << "step " << step << "  loss " << loss.data_at(0, 0) << std::endl;
        }

        for (std::size_t i = 0; i < W.node->data.size(); i++) {
            W.node->data[i] -= learning_rate * W.node->grads[i];
            W.node->grads[i] = 0;
        }
    }

    // the 3 likeliest letters after each of these
    for (const char c : std::string("tqa ")) {
        const Tensor probs = softmax(matmul(one_hot(encode(std::string(1, c), vocab), vocab.size()), W));
        std::vector<std::size_t> order(vocab.size());
        for (std::size_t i = 0; i < order.size(); i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return probs.data_at(0, a) > probs.data_at(0, b);
        });

        std::cout << "after [" << c << "]:";
        for (std::size_t i = 0; i < 3; i++) {
            std::cout << "  [" << vocab[order[i]] << "] " << 100 * probs.data_at(0, order[i]) << "%";
        }
        std::cout << "\n";
    }

    std::mt19937 rng(42);
    std::size_t id = encode("t", vocab)[0];

    std::cout << "\n";
    for (int i = 0; i < 300; i++) {
        std::cout << vocab[id];
        id = sample(softmax(matmul(one_hot({id}, vocab.size()), W)), rng);
    }
    std::cout << "\n";

    return 0;
}