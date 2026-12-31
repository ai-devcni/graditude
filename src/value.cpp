#include "graditude/value.hpp"

#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace graditude {

Value::Value(double data) : node_(std::make_shared<Node>(data)) {}

Value::Value(std::shared_ptr<Node> node) : node_(std::move(node)) {}

double Value::data() const noexcept { return node_->data; }

double Value::grad() const noexcept { return node_->grad; }

Value Value::make_operation(const Value& left, const Value& right, double data,
                            double left_derivative, double right_derivative) {
    auto result = std::make_shared<Node>(data);
    // Ownership points from each result to its inputs, so graph edges cannot
    // form shared_ptr cycles.
    result->parents = {left.node_, right.node_};
    result->left_derivative = left_derivative;
    result->right_derivative = right_derivative;
    return Value(std::move(result));
}

Value operator+(const Value& left, const Value& right) {
    return Value::make_operation(left, right, left.data() + right.data(), 1.0, 1.0);
}

Value operator*(const Value& left, const Value& right) {
    return Value::make_operation(left, right, left.data() * right.data(),
                                 right.data(), left.data());
}

Value operator+(const Value& left, double right) { return left + Value(right); }
Value operator+(double left, const Value& right) { return Value(left) + right; }
Value operator*(const Value& left, double right) { return left * Value(right); }
Value operator*(double left, const Value& right) { return Value(left) * right; }

void Value::backward() {
    std::vector<std::shared_ptr<Node>> ordering;
    std::unordered_set<const Node*> visited;

    // Mark nodes before descending so shared inputs are visited once.
    const auto visit = [&](const auto& self, const std::shared_ptr<Node>& node) -> void {
        if (!visited.insert(node.get()).second) {
            return;
        }
        for (const auto& parent : node->parents) {
            self(self, parent);
        }
        ordering.push_back(node);
    };
    visit(visit, node_);

    // Keep this pass's adjoints separate from stored gradients. Otherwise a
    // second backward() would propagate old intermediate gradients again.
    std::unordered_map<const Node*, double> pass_gradients;
    pass_gradients[node_.get()] = 1.0;
    node_->grad += 1.0;
    for (auto current = ordering.rbegin(); current != ordering.rend(); ++current) {
        const auto& node = *current;
        const double pass_gradient = pass_gradients[node.get()];
        if (node->parents.empty()) {
            continue;
        }
        const double left_contribution = pass_gradient * node->left_derivative;
        const double right_contribution = pass_gradient * node->right_derivative;
        node->parents[0]->grad += left_contribution;
        node->parents[1]->grad += right_contribution;
        pass_gradients[node->parents[0].get()] += left_contribution;
        pass_gradients[node->parents[1].get()] += right_contribution;
    }
}

void Value::reset_grad() {
    std::vector<std::shared_ptr<Node>> pending{node_};
    std::unordered_set<const Node*> visited;
    while (!pending.empty()) {
        auto node = std::move(pending.back());
        pending.pop_back();
        if (!visited.insert(node.get()).second) {
            continue;
        }
        node->grad = 0.0;
        pending.insert(pending.end(), node->parents.begin(), node->parents.end());
    }
}

} // namespace graditude
