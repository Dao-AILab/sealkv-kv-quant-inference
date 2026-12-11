#include <hip/hip_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include <stdexcept>

namespace py = pybind11;
using Launcher = hipError_t (*)(const uintptr_t *, const int64_t *, float, hipStream_t);
template <int P, int S> static void bind(py::module_ &m, const char *name, Launcher launch) {
    m.def(name, [launch](const std::array<uintptr_t, P> &ptr, const std::array<int64_t, S> &shape,
                         float scale, uintptr_t stream) {
        auto error = launch(ptr.data(), shape.data(), scale, reinterpret_cast<hipStream_t>(stream));
        if (error != hipSuccess)
            throw std::runtime_error(hipGetErrorString(error));
    });
}
#define LAUNCHER(name) extern hipError_t name(const uintptr_t *, const int64_t *, float, hipStream_t)
LAUNCHER(decode);
LAUNCHER(merge);
LAUNCHER(encode);
LAUNCHER(seal);
LAUNCHER(deviation);
LAUNCHER(rotation);
LAUNCHER(bump);
PYBIND11_MODULE(_sealkv_native_hip, m) {
    bind<16, 10>(m, "decode", decode);
    bind<3, 2>(m, "merge", merge);
    bind<8, 10>(m, "encode", encode);
    bind<9, 9>(m, "seal", seal);
    bind<2, 1>(m, "deviation", deviation);
    bind<11, 11>(m, "rotation", rotation);
    bind<2, 2>(m, "bump", bump);
}
