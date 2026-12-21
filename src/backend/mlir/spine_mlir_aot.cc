// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_aot.h"
#include "core/core.h"

#include <dlfcn.h>
#include <sys/wait.h>

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "epc_cli/spine_epc_sink.h"
#include "utils/process_runner.h"
#include "utils/utils.h"

namespace spacemit::backend {
namespace {

std::filesystem::path FindInstalledRiscvKit() {
    Dl_info location{};
    if (::dladdr(reinterpret_cast<void *>(&FindInstalledRiscvKit), &location) && location.dli_fname) {
        auto dir = std::filesystem::absolute(location.dli_fname).parent_path();
        // The provider may be installed one directory below the other libraries.
        for (int level = 0; level < 3 && !dir.empty(); ++level, dir = dir.parent_path()) {
            const auto kit = dir / "ccpkg";
            if (std::filesystem::is_regular_file(kit / "lib" / "riscv64" / "target.txt")) {
                return kit;
            }
        }
    }
    SPINE_THROW_EX(
        "cannot locate RISC-V ccpkg for MLIR EPC export; specify --ccpkg-dir or set "
        "SPACEMIT_EPC_DEVICE_CCPKG_DIR");
}

std::string Quote(const std::string & argument) {
    std::string quoted = "'";
    for (const char c : argument) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted += c;
        }
    }
    return quoted + "'";
}

std::vector<core::SpineTensorDesc> DescribeBoundary(const std::vector<std::string> & names,
                                                    const MlirTensorInfos &          infos) {
    std::vector<core::SpineTensorDesc> descs;
    descs.reserve(names.size());
    for (const auto & name : names) {
        const auto & info = infos.at(name);
        SPINE_EXPECT(name.find('\0') == std::string::npos, "MLIR EPC tensor name contains a NUL");
        SPINE_EXPECT(info.element_strides.empty(), "MLIR EPC boundary tensor {} requires compact metadata", name);
        const auto view  = core::MakeTensor(nullptr, info.dtype, info.shape.size(), info.shape.data());
        const auto bytes = epc::EpcCompactTensorBytes(view);
        SPINE_EXPECT(bytes, "MLIR EPC boundary tensor {} has invalid geometry or dtype {}", name,
                     core::DTypeName(info.dtype));
        descs.push_back({ name.c_str(), bytes, SPINE_CACHE_LINE, view });
    }
    return descs;
}

void EmitMemrefGeometry(std::ostringstream & out, const char * name, const std::vector<core::SpineTensorDesc> & descs) {
    out << "std::array<SpineMLIRMemref, " << descs.size() << "> Make" << name << "() {\n";
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto & tensor = descs[i].mem;
        out << "    static const int64_t shape" << i << "[] = { ";
        for (int32_t axis = 0; axis < tensor.ndim; ++axis) {
            out << tensor.shape[axis] << ", ";
        }
        out << "};\n";
        out << "    static const int64_t strides" << i << "[] = { ";
        auto stride = descs[i].ElementCount();
        for (int32_t axis = 0; axis < tensor.ndim; ++axis) {
            stride /= static_cast<size_t>(tensor.shape[axis]);
            out << stride << ", ";
        }
        out << "};\n";
    }
    out << "    return {{\n";
    for (size_t i = 0; i < descs.size(); ++i) {
        out << "        { nullptr, 0, const_cast<int64_t *>(shape" << i << "), const_cast<int64_t *>(strides" << i
            << "), " << descs[i].mem.ndim << " },\n";
    }
    out << "    }};\n}\n\n";
}

std::string GenerateShimSource(const std::string & entry_symbol, const epc::SpineEpcArtifacts & artifacts) {
    std::ostringstream out;
    out << R"shim(#include <array>
#include <cstdint>
#include "spacemit_epc_core.h"
#include "speir/Runtime/ABI/SpineMlir.h"
#include "spert.hpp"

extern "C" int )shim"
        << entry_symbol << R"shim((SpineMlirContext, SpineMLIRMemref **, int64_t, SpineMLIRMemref **, int64_t);

namespace {
)shim";
    EmitMemrefGeometry(out, "Inputs", artifacts.inputs);
    EmitMemrefGeometry(out, "Outputs", artifacts.outputs);
    out << R"shim(template <size_t N, class Pointer>
auto BindMemrefs(std::array<SpineMLIRMemref, N> & memrefs, Pointer * bases) {
    std::array<SpineMLIRMemref *, N> pointers{};
    for (size_t i = 0; i < N; ++i) {
        memrefs[i].ptr = const_cast<void *>(bases[i]);
        pointers[i] = &memrefs[i];
    }
    return pointers;
}
}  // namespace

extern "C" uint32_t SpineTileCompilerABIVersion_)shim"
        << artifacts.symbol_hex << R"shim(() {
    return mlir::speir::kSpineCompilerRuntimeABIVersion;
}

extern "C" int32_t SpineTileCompilerForwardPrepare_)shim"
        << artifacts.symbol_hex << R"shim((
    mlir::speir::SpineCompilerRuntimeContext * ctx) {
    constexpr uint32_t constant_count = )shim"
        << artifacts.constants.size() << R"shim(;
    if (!ctx || ctx->constant_buffer_count != constant_count || (constant_count && !ctx->constant_buffer)) {
        return -1;
    }
    if constexpr (constant_count != 0) {
        SpineMlirRuntimeContext mlir_ctx{};
        mlir_ctx.abi_version = SPINE_MLIR_ABI_VERSION;
        for (uint32_t slot = 0; slot < constant_count; ++slot) {
            if (!ctx->constant_buffer[slot] ||
                bind_const(&mlir_ctx, slot, ctx->constant_buffer[slot]) != SPINE_MLIR_STATUS_OK) {
                return -2;
            }
        }
    }
    return 0;
}

extern "C" int32_t SpineTileCompilerForward_)shim"
        << artifacts.symbol_hex << R"shim((
    mlir::speir::SpineCompilerRuntimeContext * ctx, const void * const * input_bases, int64_t input_count,
    void * const * output_bases, int64_t output_count) {
    if (!ctx || !ctx->stream || !ctx->launch_future) {
        return -1;
    }
    auto * stream = static_cast<spert::Stream *>(ctx->stream);
    auto * future = static_cast<spert::Future *>(ctx->launch_future);
    // EPC waits on a Future. Retire this marker before MLIR synchronously
    // dispatches onto the same stream.
    *future = stream->launch(spert::Grid(1), [](spert::Context *) {});
    if (!future->valid() || future->sync() != spert::Status::Ok) {
        return -2;
    }
    auto input_memrefs = MakeInputs();
    auto output_memrefs = MakeOutputs();
    if (input_count != static_cast<int64_t>(input_memrefs.size()) ||
        output_count != static_cast<int64_t>(output_memrefs.size()) ||
        (input_count && !input_bases) || (output_count && !output_bases)) {
        return -3;
    }
    auto input_ptrs = BindMemrefs(input_memrefs, input_bases);
    auto output_ptrs = BindMemrefs(output_memrefs, output_bases);
    SpineMlirRuntimeContext mlir_ctx{};
    mlir_ctx.abi_version = SPINE_MLIR_ABI_VERSION;
    mlir_ctx.stream_handle = reinterpret_cast<int64_t>(stream->raw());
    mlir_ctx.num_threads = ctx->num_threads;
    return )shim"
        << entry_symbol << R"shim((&mlir_ctx, input_ptrs.data(), input_count, output_ptrs.data(), output_count);
}
)shim";
    return out.str();
}

std::vector<uint8_t> PackConstants(const framework::SpineGraph & graph,
                                   const ConstantIndexMap &      constant_indices,
                                   epc::SpineEpcArtifacts &      artifacts) {
    // The builder defines the bind_const order. Preserve it when serializing
    // the raw ONNX initializers so MLIR can pack them during its first Forward.
    std::vector<const std::string *> slots(constant_indices.size(), nullptr);
    for (const auto & [name, index] : constant_indices) {
        SPINE_EXPECT(index < slots.size() && !slots[index], "MLIR EPC constant {} has invalid slot {}", name, index);
        slots[index] = &name;
    }
    constexpr auto alignment   = SPINE_CACHE_LINE;
    size_t         total_bytes = 0;
    artifacts.constants.reserve(slots.size());
    for (size_t slot = 0; slot < slots.size(); ++slot) {
        SPINE_EXPECT(slots[slot], "MLIR EPC constant slot {} is unassigned", slot);
        const auto & name        = *slots[slot];
        const auto * initializer = graph.GetInitializer(name);
        SPINE_EXPECT(initializer && initializer->is_constant, "MLIR EPC constant {} has no immutable data", name);
        const auto & data = initializer->RawData();
        SPINE_EXPECT(!data.empty(), "MLIR EPC constant {} has no payload", name);
        const auto padding = (alignment - total_bytes % alignment) % alignment;
        SPINE_EXPECT(epc::kMaxTensorBytes - total_bytes >= padding &&
                         epc::kMaxTensorBytes - total_bytes - padding >= data.size(),
                     "MLIR EPC constant arena is too large");
        const auto offset = total_bytes + padding;
        total_bytes       = offset + data.size();
        artifacts.constants.push_back(
            { static_cast<int64_t>(slot), static_cast<int64_t>(offset), static_cast<int64_t>(data.size()), name });
    }
    // Reserve the final size once. Only alignment gaps need zero filling.
    std::vector<uint8_t> arena;
    arena.reserve(total_bytes);
    for (const auto & view : artifacts.constants) {
        const auto & data = graph.GetInitializer(view.name)->RawData();
        arena.resize(static_cast<size_t>(view.offset));
        arena.insert(arena.end(), data.begin(), data.end());
    }
    return arena;
}

}  // namespace

void ExportMlirEpcBundle(epc::SpineEpcSink &              sink,
                         const framework::SpineGraph &    graph,
                         const ConstantIndexMap &         constant_indices,
                         const std::vector<std::string> & inputs,
                         const std::vector<std::string> & outputs,
                         const MlirTensorInfos &          infos,
                         const std::filesystem::path &    node_object,
                         const std::string &              entry_symbol,
                         const std::string &              riscv_cxx,
                         const std::string &              ccpkg_dir,
                         epc::SpineEpcArtifacts           artifacts) {
    artifacts.inputs               = DescribeBoundary(inputs, infos);
    artifacts.outputs              = DescribeBoundary(outputs, infos);
    const auto arena               = PackConstants(graph, constant_indices, artifacts);
    artifacts.constant_arena       = arena.empty() ? nullptr : arena.data();
    artifacts.constant_arena_bytes = arena.size();

    const auto kit      = ccpkg_dir.empty() ? FindInstalledRiscvKit() : std::filesystem::path(ccpkg_dir);
    const auto core_lib = kit / "lib" / "riscv64" / "libspacemit_core.so";
    SPINE_EXPECT(std::filesystem::is_regular_file(core_lib), "missing MLIR EPC target core {}", core_lib.string());

    auto base = node_object;
    base.replace_extension();
    const auto shim_source = base.string() + "_shim.cc";
    const auto bundle_dso  = base.string() + "_bundle.so";
    {
        std::ofstream out(shim_source);
        out << GenerateShimSource(entry_symbol, artifacts);
        out.close();
        SPINE_EXPECT(out, "cannot write MLIR EPC shim {}", shim_source);
    }
    const auto march = artifacts.march.empty() ? "rv64gcv" : artifacts.march;
    const auto command =
        fmt::format("{} -march={} -std=c++17 -O2 -fPIC -shared -Wl,-z,defs -I{} {} {} {} -lspert -o {}",
                    Quote(riscv_cxx), march, Quote((kit / "include").string()), Quote(shim_source),
                    Quote(node_object.string()), Quote(core_lib.string()), Quote(bundle_dso));
    // No shell: the link runs through fork + execvp with the arguments
    // passed verbatim (the quoted command above is kept for error messages).
    const auto result =
        ::spacemit::utils::RunProcess({ riscv_cxx, "-march=" + std::string(march), "-std=c++17", "-O2", "-fPIC",
                                        "-shared", "-Wl,-z,defs", "-I" + (kit / "include").string(), shim_source,
                                        node_object.string(), core_lib.string(), "-lspert", "-o", bundle_dso });
    if (!result.exited) {
        SPINE_THROW_EX("MLIR EPC link terminated by signal {}: {}", result.signal, command);
    }
    SPINE_EXPECT(result.exit_code == 0, "MLIR EPC link failed with exit code {}: {}", result.exit_code, command);
    artifacts.shared_object = bundle_dso;
    sink.Export(artifacts);
}

}  // namespace spacemit::backend
