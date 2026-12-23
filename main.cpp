#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#include <unordered_set>
#include <string>

enum class Operator { NONE, ADD, MUL };

struct Node {
    double data = 0.0;
    double grad = 0.0;
    Operator op = Operator::NONE;
    std::vector<std::shared_ptr<Node>> inputs = {};
};

struct Value {
    std::shared_ptr<Node> node;

    explicit Value(double data, Operator op=Operator::NONE, std::vector<std::shared_ptr<Node>> inputs={}) 
    : node(std::make_shared<Node>(data, 0.0, op, std::move(inputs))) {}
};

void print(const std::string& name, const Value& v) {
    std::cout << name << ": data=" << v.node->data << " grad=" << v.node->grad << "\n";
}

Value operator+(const Value& v1, const Value& v2) {
    return Value{v1.node->data + v2.node->data, Operator::ADD, {v1.node, v2.node}};
}

Value operator*(const Value& v1, const Value& v2) {
    return Value{v1.node->data * v2.node->data, Operator::MUL, {v1.node, v2.node}};
}

void backward_step(const Node& node) {
    if (node.inputs.empty()) return;

    const std::shared_ptr<Node>& n1 = node.inputs[0];
    const std::shared_ptr<Node>& n2 = node.inputs[1];

    switch (node.op) {
        case Operator::ADD: 
            if (n1!=nullptr) {
                n1->grad += node.grad;
            }
            n2->grad += node.grad;
            break;

        case Operator::MUL:
            n1->grad += node.grad*n2->data;
            n2->grad += node.grad*n1->data;
            break;
        case Operator::NONE: 
            break;
    }
}

void make_node_list(Node *node, std::vector<Node*> &order, std::unordered_set<Node*> &visited) {
    if (visited.find(node) != visited.end()) {
        return;
    }

    visited.insert(node);

    for (const auto& n : node->inputs) {
        make_node_list(n.get(), order, visited);
    }

    order.push_back(node);
}

void backward(const Value& output) {
    std::vector<Node*> nodes_vec;
    std::unordered_set<Node*> visited_nodes;

    make_node_list(output.node.get(), nodes_vec, visited_nodes);
    int num_nodes = nodes_vec.size();

    output.node->grad = 1;

    for (int i=(num_nodes-1); i>=0; i--) {
        backward_step(*(nodes_vec[i]));
    }
}

int main() {
    Value a{2.0};
    Value b{3.0};

    Value L = a * b + a;

    backward(L);
    print("L", L);
    print("a", a);
    print("b", b);

    Value a2{2.0};
    Value b2{3.0};

    Value d = a2 * b2;
    Value e = d + a2;
    L = d * e;

    backward(L);
    print("L", L);
    print("d", d);
    print("e", e);
    print("a2", a2);
    print("b2", b2);

    return 0;
}