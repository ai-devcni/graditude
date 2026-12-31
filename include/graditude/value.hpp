#pragma once

#include <memory>
#include <vector>

namespace graditude {

// A scalar value and its place in a small reverse-mode computation graph.
class Value {
public:
    explicit Value(double data);

    [[nodiscard]] double data() const noexcept;
    [[nodiscard]] double grad() const noexcept;

    // Gradients accumulate across backward() calls until reset_grad() is called.
    void backward();

    // Reset this value and every input reachable from it to a zero gradient.
    void reset_grad();

    friend Value operator+(const Value& left, const Value& right);
    friend Value operator*(const Value& left, const Value& right);
    friend Value operator+(const Value& left, double right);
    friend Value operator+(double left, const Value& right);
    friend Value operator*(const Value& left, double right);
    friend Value operator*(double left, const Value& right);

private:
    struct Node {
        explicit Node(double value) : data(value) {}

        double data;
        double grad = 0.0;
        std::vector<std::shared_ptr<Node>> parents;
        double left_derivative = 0.0;
        double right_derivative = 0.0;
    };

    explicit Value(std::shared_ptr<Node> node);
    static Value make_operation(const Value& left, const Value& right,
                                double data, double left_derivative,
                                double right_derivative);

    std::shared_ptr<Node> node_;
};

} // namespace graditude
