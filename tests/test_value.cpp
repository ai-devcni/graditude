#include "graditude/value.hpp"

#include <cmath>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect_near(const std::string& name, double actual, double expected) {
    if (std::abs(actual - expected) > 1e-12) {
        std::cerr << name << ": expected " << expected << ", got " << actual << '\n';
        ++failures;
    }
}

void test_square_plus_input() {
    graditude::Value x(3.0);
    auto y = x * x + x;
    expect_near("x*x+x data", y.data(), 12.0);
    y.backward();
    expect_near("d(x*x+x)/dx", x.grad(), 7.0);
}

void test_repeated_input() {
    graditude::Value x(4.0);
    auto y = x * x;
    y.backward();
    expect_near("d(x*x)/dx with repeated input", x.grad(), 8.0);
}

void test_addition() {
    graditude::Value a(2.0);
    graditude::Value b(5.0);
    auto y = a + b;
    expect_near("a+b data", y.data(), 7.0);
    y.backward();
    expect_near("d(a+b)/da", a.grad(), 1.0);
    expect_near("d(a+b)/db", b.grad(), 1.0);
}

void test_distinct_multiplication_inputs() {
    graditude::Value a(2.0);
    graditude::Value b(5.0);
    auto y = a * b;
    expect_near("a*b data", y.data(), 10.0);
    y.backward();
    expect_near("d(a*b)/da", a.grad(), 5.0);
    expect_near("d(a*b)/db", b.grad(), 2.0);
}

void test_accumulation_and_reset() {
    graditude::Value x(3.0);
    auto y = x * x + x;
    y.backward();
    y.backward();
    expect_near("gradient after two backward calls", x.grad(), 14.0);

    y.reset_grad();
    expect_near("output gradient after reset", y.grad(), 0.0);
    expect_near("input gradient after reset", x.grad(), 0.0);
    y.backward();
    expect_near("gradient after reset and backward", x.grad(), 7.0);
}

void test_scalar_operations() {
    graditude::Value x(3.0);
    auto y = 2.0 + x * 4.0;
    expect_near("scalar operations data", y.data(), 14.0);
    y.backward();
    expect_near("scalar operations gradient", x.grad(), 4.0);
}

} // namespace

int main() {
    test_square_plus_input();
    test_repeated_input();
    test_addition();
    test_distinct_multiplication_inputs();
    test_accumulation_and_reset();
    test_scalar_operations();

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "All graditude tests passed\n";
    return 0;
}
