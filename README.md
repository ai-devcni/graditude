# graditude

`graditude` is a small educational reverse-mode automatic differentiation engine for scalar `double` values. It implements addition, multiplication and operations with plain `double` values using only C++20 and the standard library.

## Design

Each `Value` is a lightweight handle to a shared graph node. A node stores its data, gradient, input nodes and the local derivatives needed by its operation. Operation nodes own their input nodes through `std::shared_ptr`; edges only point from results to inputs, so the ownership graph has no cycles. Leaf nodes have no parents.

`backward()` uses a visited set to build a topological ordering, seeds the output gradient by adding `1`, then walks the ordering in reverse. Each edge adds its local derivative times the node gradient to its parent, which correctly handles shared inputs and multiple paths.

Gradients accumulate across calls to `backward()`. Call `reset_grad()` on the output before an independent pass; it clears that value and every input reachable from it. For example, calling `backward()` twice on `y = x * x + x` at `x = 3` leaves `x.grad()` equal to `14`; calling `y.reset_grad()` and then `y.backward()` leaves it equal to `7`.

## Build and test

From the project directory, configure and build with CMake, then run the test executable through CTest:

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

A C++20 compiler and CMake are required. The project has no third-party dependencies.
