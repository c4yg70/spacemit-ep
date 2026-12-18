// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_graph_executor.h"
#include "backend/mlir/spine_mlir_aot.h"
#include "epc_cli/spine_epc_sink.h"

#include "backend/mlir/spine_mlir_env.h"
#include "backend/mlir/spine_mlir_readable_dump.h"
#include "backend/mlir/spine_mlir_runtime.h"
#include "backend/mlir/spine_mlir_shape_inference.h"
#include "core/env.h"
#include "framework/spine_graph_executor.h"
#include "utils/process_runner.h"
#include "utils/utils.h"

#include <dlfcn.h>

#include "backend/mlir/spine_mlir_builder.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "llvm/Support/raw_ostream.h"

namespace spacemit::backend {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineGraphExecutor;

namespace {

std::filesystem::path GetMlirCacheDir() {
    auto cache_dir =
        ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(SPACEMIT_EP_MLIR_CACHE_DIR, "");
    if (cache_dir.empty()) {
        cache_dir = (std::filesystem::temp_directory_path() / "spacemit_ep_mlir_modules").string();
    }
    std::filesystem::create_directories(cache_dir);
    return cache_dir;
}

void DumpMlirModule(mlir::ModuleOp module, const std::string & path, const std::string & node_name) {
    std::error_code      ec;
    llvm::raw_fd_ostream os(path, ec);
    if (ec) {
        SPINE_THROW_EX("failed to open MLIR module dump file {}: {}", path, ec.message());
    }
    size_t op_count = 0;
    module->walk([&](mlir::Operation *) { ++op_count; });
    SPINE_LOG(INFO, "SpineMlir node {} dump module begin path {} regions {} ops {}", node_name, path,
              module->getNumRegions(), op_count);

    // Always bytecode: MLIR's text printer (Operation::print -> AsmState ->
    // MLIRContext::getLoadedDialects -> qsort_r) segfaults inside RISC-V glibc
    // msort_with_tmp. The bytecode writer bypasses AsmState entirely. To view
    // as text: `spine-graph-opt <file> -o <out.mlir>` (spine-graph-opt's text
    // printer does not hit the qsort_r crash on the round-tripped IR).
    auto result = mlir::writeBytecodeToFile(module, os);
    if (mlir::failed(result)) {
        SPINE_LOG(WARNING, "SpineMlir node {} bytecode write FAILED path {}", node_name, path);
    }
    // No trailing newline: bytecode parser rejects extra bytes after the
    // bytecode section ("attempting to parse a byte at the end of the
    // bytecode").

    SPINE_LOG(INFO, "SpineMlir node {} dump module done path {} regions {} ops {}", node_name, path,
              module->getNumRegions(), op_count);
}

std::string ShellQuote(const std::string & value) {
    std::string quoted = "'";
    for (char c : value) {
        if (c == '\'') {
            quoted += "'\\''";
        } else {
            quoted += c;
        }
    }
    quoted += "'";
    return quoted;
}

void RunCommand(const std::vector<std::string> & argv, const std::string & action, const std::string & node_name) {
    // No shell: argv reaches execvp verbatim, PATH lookup applies as usual.
    const auto result = ::spacemit::utils::RunProcess(argv);
    if (!result.exited || result.exit_code != 0) {
        std::string command;
        for (const auto & arg : argv) {
            command += (command.empty() ? "" : " ") + ShellQuote(arg);
        }
        SPINE_THROW_EX("SpineMlir node {} failed to {}: {}", node_name, action,
                       result.exited ? fmt::format("exit code {}, command={}", result.exit_code, command) :
                                       fmt::format("terminated by signal {}, command={}", result.signal, command));
    }
}

// Exit status of a probe command: 0 when the tool ran successfully, non-zero
// otherwise (including tool-not-found, which execvp reports as exit 127).
int ProbeCommand(const std::vector<std::string> & argv) {
    const auto result = ::spacemit::utils::RunProcess(argv);
    return result.exited ? result.exit_code : 128 + result.signal;
}

bool RemoveTrailingLocation(std::string & line) {
    const auto loc = line.rfind(" loc(");
    if (loc == std::string::npos || line.empty() || line.back() != ')') {
        return false;
    }
    line.erase(loc);
    return true;
}

void RemoveUnknownLocations(std::string & line) {
    constexpr const char * kUnknown = " loc(unknown)";
    for (auto pos = line.find(kUnknown); pos != std::string::npos; pos = line.find(kUnknown)) {
        line.erase(pos, std::char_traits<char>::length(kUnknown));
    }
}

void PromoteCurrentSharedObjectSymbols() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&PromoteCurrentSharedObjectSymbols), &info) == 0 || info.dli_fname == nullptr) {
        return;
    }

    auto * handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
    if (handle == nullptr) {
        handle = dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL);
    }
    if (handle != nullptr) {
        dlclose(handle);
    }
}

}  // namespace

bool SimplifyReadableMlirDump(const std::string & path, std::string & error) {
    std::ifstream input(path);
    if (!input) {
        error = "cannot open " + path;
        return false;
    }
    std::vector<std::string> lines;
    std::string              line;
    while (std::getline(input, line)) {
        lines.push_back(std::move(line));
    }
    if (input.bad() || lines.empty()) {
        error = "cannot read " + path;
        return false;
    }

    std::vector<size_t> generic_indents;
    for (std::string & current : lines) {
        const auto indent = current.find_first_not_of(' ');
        if (current.find("linalg.generic") != std::string::npos && !current.empty() && current.back() == '{') {
            generic_indents.push_back(indent);
        } else if (!generic_indents.empty() && indent == generic_indents.back() &&
                   current.compare(indent, 4, "} ->") == 0) {
            RemoveTrailingLocation(current);
            generic_indents.pop_back();
        }
        RemoveUnknownLocations(current);
    }
    if (!generic_indents.empty()) {
        error = "unmatched linalg.generic in " + path;
        return false;
    }
    if (lines.back().compare(0, 6, "} loc(") == 0) {
        RemoveTrailingLocation(lines.back());
    }

    const std::string temporary = path + ".readable.tmp";
    std::ofstream     output(temporary, std::ios::trunc);
    if (!output) {
        error = "cannot open " + temporary;
        return false;
    }
    for (const auto & result : lines) {
        output << result << '\n';
    }
    output.close();
    if (!output) {
        error = "cannot write " + temporary;
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
        error = "cannot replace " + path + ": " + ec.message();
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return false;
    }
    return true;
}

SpineMlirGraphExecutor::SpineMlirGraphExecutor(std::unique_ptr<framework::SpineGraph>  graph,
                                               const framework::SpineExecutorOptions & options,
                                               const SpineMlirExecutorOptions &        mlir_options) :
    framework::SpineGraphExecutor(std::move(graph), options),
    mlir_options_(mlir_options) {
    SPINE_EXPECT(GetThreadNum() >= 1 && GetThreadNum() <= INT_MAX,
                 "MLIR thread count must be at least 1 and below the compiler ABI range, got {}", GetThreadNum());
}

SpineMlirGraphExecutor::~SpineMlirGraphExecutor() {
    UnloadMlirSo();
}

void SpineMlirGraphExecutor::UnloadMlirSo() {
    // The entry ABI is synchronous and drains the stream before returning.
    // Unload code before releasing the buffers cached by that module.
    if (mlir_so_handle_) {
        dlclose(mlir_so_handle_);
    }
    mlir_so_handle_              = nullptr;
    mlir_run_fn_                 = nullptr;
    mlir_bind_const_fn_          = nullptr;
    runtime_ctx_.stream_handle   = 0;
    runtime_ctx_.executor_handle = 0;
    constants_bound_             = false;
    resources_.reset();
}

void SpineMlirGraphExecutor::Compile() {
    SPINE_EXPECT(!failed_, "MLIR executor cannot reuse a failed compilation");
    try {
        MlirShapeInputs          inputs;
        std::vector<std::string> input_names;
        for (const auto & binding : GetRuntimeInputs()) {
            const auto & name   = ordered_inputs_[binding.index];
            const auto & tensor = *binding.tensor;
            if (mlir_options_.epc_sink) {
                // A runtime input may already have a default value. Its bytes cannot
                // establish a static shape because callers may override that value.
                const auto * port = subgraph_->GetSpineTensor(name);
                SPINE_EXPECT(port && port->HasKnownRank() && !port->Dim().empty(),
                             "MLIR EPC input {} requires a known positive rank", name);
                inputs.emplace(name, MlirShapeInput{
                                         { port->Type(), port->Dim() },
                                         nullptr
                });
            } else {
                SPINE_EXPECT(tensor.IsPresent(), "MLIR missing runtime input {}", name);
                inputs.emplace(name, MlirShapeInput{ tensor.Info(), tensor.GetBufferRaw() });
            }
            input_names.push_back(name);
        }
        auto       signature = InputSignature();
        const auto infos     = InferMlirGraphShapes(*subgraph_, inputs);
        for (const auto & [name, info] : infos) {
            signature.push_back(core::DTypeKey(info.dtype));
            signature.push_back(static_cast<int64_t>(info.shape.size()));
            signature.insert(signature.end(), info.shape.begin(), info.shape.end());
        }
        if (mlir_run_fn_ && signature == compiled_signature_ && input_names == runtime_inputs_ &&
            ordered_outputs_ == runtime_outputs_) {
            return;
        }

        runtime_inputs_  = std::move(input_names);
        runtime_outputs_ = ordered_outputs_;
        for (const auto & name : runtime_outputs_) {
            SPINE_EXPECT(infos.count(name), "MLIR output {} metadata is unavailable", name);
        }
        BuildModule(infos);
        for (const auto & name : runtime_outputs_) {
            const auto found = infos.find(name);
            Output(name).Reset(found->second);
        }
        compiled_signature_ = std::move(signature);
        MaybeDumpSubgraph();
    } catch (const std::exception & error) {
        failed_ = true;
        compiled_signature_.clear();
        UnloadMlirSo();
        SPINE_THROW_EX("MLIR compilation failed for graph {}: {}", GetGraphName(), error.what());
    } catch (...) {
        failed_ = true;
        compiled_signature_.clear();
        UnloadMlirSo();
        throw;
    }
}

void SpineMlirGraphExecutor::BuildModule(const MlirTensorInfos & infos) {
    SpineMlirBuilder::Options options;
    // spine-mlir requires the four-digit hexadecimal target identifier.
    options.arch_id     = fmt::format("0x{:04X}", static_cast<uint16_t>(GetCoreArchID()));
    options.num_threads = static_cast<int>(GetThreadNum());
    static std::atomic<uint64_t> next_module{ 0 };
    mlir_entry_symbol_ =
        fmt::format("spine_mlir_{}_{}_{}", std::chrono::high_resolution_clock::now().time_since_epoch().count(),
                    reinterpret_cast<uintptr_t>(this), next_module.fetch_add(1));
    SpineMlirBuilder builder(options);
    const auto       module =
        builder.BuildModule(*subgraph_, constant_index_map_, runtime_inputs_, runtime_outputs_, mlir_entry_symbol_);
    SPINE_EXPECT(module && builder.ok(), "MLIR graph {} failed to build: {}", GetGraphName(), builder.error());
    CompileMlirSo(module, infos);
    if (!mlir_options_.epc_sink) {
        LoadMlirSo();
    }
}

void SpineMlirGraphExecutor::CompileMlirSo(mlir::ModuleOp module, const MlirTensorInfos & infos) {
    auto cache_dir = GetMlirCacheDir();
    auto base_name = mlir_entry_symbol_;

    mlir_module_path_     = (cache_dir / fmt::format("{}.mlir", base_name)).string();
    auto       llvm_mlir  = (cache_dir / fmt::format("{}_llvm_dialect.mlir", base_name)).string();
    auto       llvm_ir    = (cache_dir / fmt::format("{}.ll", base_name)).string();
    const auto llc_output = (cache_dir / (base_name + (mlir_options_.epc_sink ? ".o" : ".s"))).string();
    mlir_so_path_         = (cache_dir / fmt::format("{}.so", base_name)).string();

    SPINE_LOG(INFO, "SpineMlir node {} compile so paths mlir {} llvm_mlir {} llvm_ir {} llc output {} so {}",
              GetGraphName(), mlir_module_path_, llvm_mlir, llvm_ir, llc_output, mlir_so_path_);
    DumpMlirModule(module, mlir_module_path_, GetGraphName());

    auto         spine_graph_opt = ResolveMlirTool(SPACEMIT_EP_MLIR_GRAPH_OPT, "spine-graph-opt");
    auto         mlir_translate  = ResolveMlirTool(SPACEMIT_EP_MLIR_TRANSLATE, "mlir-translate");
    auto         llc             = ResolveMlirTool(SPACEMIT_EP_MLIR_LLC, "llc");
    const char * target_name     = spert::backend_name(GetBackendHandle());
    SPINE_EXPECT(target_name != nullptr && *target_name != '\0',
                 "SpineMlir node {} has unsupported target arch 0x{:04X}", GetGraphName(),
                 static_cast<uint16_t>(GetCoreArchID()));
    const std::string target_flag  = std::string("-mtarget=") + target_name;
    // The device C++ compiler comes from the shared SPACEMIT_EPC_DEVICE_CXX
    // provider option (SPACEMIT_EPC_DEVICE_CXX env var as fallback, same as
    // TileCompiler); the default is the standard toolchain binary name.
    const std::string riscv_cxx    = !mlir_options_.device_cxx.empty() ?
                                         mlir_options_.device_cxx :
                                         ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
                                          core::SPACEMIT_EPC_DEVICE_CXX, "riscv64-unknown-linux-gnu-g++");
    // Target ISA for the compile/link steps; the shared SPACEMIT_EPC_DEVICE_MARCH
    // provider option overrides the backend's default rv64gcv selection.
    const std::string target_march = !mlir_options_.device_march.empty() ? mlir_options_.device_march : "rv64gcv";

    auto pipeline =
        ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(SPACEMIT_EP_MLIR_PIPELINE, "ref");
    std::string pipeline_flag = pipeline == "ref" ? "--spine-graph-e2e-ref-pipeline" : "--spine-graph-e2e-pipeline";
    if (mlir_options_.epc_sink && GetCoreArchID() == SpineCoreArchID::CoreArchA100 && pipeline != "ref") {
        // Probe the selected tool on an empty module; older builds reject this pipeline option.
        const auto table_pipeline = pipeline_flag + "=midend-enable-exact-gelu-table=true";
        if (ProbeCommand({ spine_graph_opt, target_flag, table_pipeline, "/dev/null", "-o", "/dev/null" }) == 0) {
            pipeline_flag = table_pipeline;
        }
    }
    RunCommand({ spine_graph_opt, target_flag, pipeline_flag, "--mlir-print-debuginfo", "--mlir-print-local-scope",
                 mlir_module_path_, "-o", llvm_mlir },
               "lower MLIR module", GetGraphName());
    RunCommand({ mlir_translate, "--mlir-to-llvmir", llvm_mlir, "-o", llvm_ir }, "translate MLIR module to LLVM IR",
               GetGraphName());
    std::string readable_error;
    if (!SimplifyReadableMlirDump(llvm_mlir, readable_error)) {
        SPINE_LOG(WARNING, "SpineMlir node {} could not simplify readable IR: {}", GetGraphName(), readable_error);
    }

    if (!mlir_options_.epc_sink && ProbeCommand({ riscv_cxx, "-x", "c++", llvm_ir, "-c", "-o", "/dev/null" }) == 0) {
        RunCommand({ riscv_cxx, "-march=" + target_march, "-O2", "-fPIC", "-shared", llvm_ir, "-o", mlir_so_path_ },
                   "compile MLIR LLVM IR to shared object", GetGraphName());
    } else {
        // Keep LLVM's CPU/VLEN and matrix ISA consistent with the graph target.
        // LLVM models K1's A60 as x60 plus the first matrix extension.
        const bool        a100     = GetCoreArchID() == SpineCoreArchID::CoreArchA100;
        const bool        a60      = GetCoreArchID() == SpineCoreArchID::CoreArchA60;
        const std::string cpu      = a100 ? "spacemit-a100" : a60 ? "spacemit-x60" : "spacemit-x100";
        std::string       features = "64bit,a,b,c,d,f,i,m,v,zfh,zvfh,zicbop,zicbom,zicboz";
        if (a100) {
            features += ",xsmtvdotii";
        } else if (a60) {
            features += ",xsmtvdot";
        }
        //
        // Host-thread memcpy safety comes from spine-mlir's HostMemcpyToLibcall
        // pass, which rewrites every constant-size llvm.memcpy inside
        // host-thread functions (cache_init / model_init) into a libc memcpy
        // call before this stage. The libc implementation is ifunc-selected
        // and uses runtime vl, so it is correct on both GP cores (VLEN=256)
        // and AI cores (VLEN=1024). The only intrinsic left in the module has
        // a runtime length, which llc cannot inline into static granules.
        RunCommand({ llc, "-O3", "--float-abi=hard", "--relocation-model=pic", "--march=riscv64", "--mattr=" + features,
                     "-mcpu=" + cpu, "-filetype=" + std::string(mlir_options_.epc_sink ? "obj" : "asm"), llvm_ir, "-o",
                     llc_output },
                   "compile MLIR LLVM IR", GetGraphName());
        if (mlir_options_.epc_sink) {
            epc::SpineEpcArtifacts artifacts;
            artifacts.region_id        = options_.model_hash;
            artifacts.symbol_hex       = fmt::format("{:016x}", artifacts.region_id);
            artifacts.grid_size        = static_cast<uint32_t>(GetThreadNum());
            artifacts.arch             = GetCoreInfoU64();
            artifacts.core_arch_id     = static_cast<uint64_t>(GetCoreArchID());
            artifacts.target_core_arch = target_name;
            artifacts.kernel_caps      = "rvv";
            artifacts.march            = target_march;
            ExportMlirEpcBundle(*mlir_options_.epc_sink, *subgraph_, constant_index_map_, runtime_inputs_,
                                runtime_outputs_, infos, llc_output, mlir_entry_symbol_, riscv_cxx,
                                mlir_options_.ccpkg_dir, std::move(artifacts));
            return;
        }
        RunCommand({ riscv_cxx, "-march=" + target_march, "-O2", "-fPIC", "-shared", llc_output, "-o", mlir_so_path_ },
                   "link MLIR shared object", GetGraphName());
    }
}

void SpineMlirGraphExecutor::LoadMlirSo() {
    SPINE_EXPECT(!mlir_so_path_.empty(), "SpineMlir node {} has empty SO path", GetGraphName());

    PromoteCurrentSharedObjectSymbols();

    // A shape change creates a new module and fresh runtime allocations.
    UnloadMlirSo();
    resources_                   = std::make_unique<SpineMlirRuntimeResources>();
    runtime_ctx_.abi_version     = SPINE_MLIR_ABI_VERSION;
    runtime_ctx_.executor_handle = reinterpret_cast<int64_t>(resources_.get());

    dlerror();
    mlir_so_handle_    = dlopen(mlir_so_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    const char * error = dlerror();
    if (error || mlir_so_handle_ == nullptr) {
        SPINE_THROW_EX("SpineMlir node {} failed to dlopen {}: {}", GetGraphName(), mlir_so_path_,
                       error ? error : "handle is null");
    }

    dlerror();
    mlir_bind_const_fn_ = reinterpret_cast<SpineMlirBindConstFn>(dlsym(mlir_so_handle_, "bind_const"));
    error               = dlerror();
    if (error) {
        mlir_bind_const_fn_ = nullptr;
    }

    dlerror();
    mlir_run_fn_ = reinterpret_cast<SpineMlirRunFn>(dlsym(mlir_so_handle_, mlir_entry_symbol_.c_str()));
    error        = dlerror();
    if (error || mlir_run_fn_ == nullptr) {
        SPINE_THROW_EX("SpineMlir node {} failed to dlsym {} from {}: {}", GetGraphName(), mlir_entry_symbol_,
                       mlir_so_path_, error ? error : "symbol is null");
    }
}

absl::Status SpineMlirGraphExecutor::RunSynchronous(spert::Stream & stream) {
    SPINE_EXPECT(mlir_run_fn_ && resources_, "MLIR graph {} has no compiled module", GetGraphName());
    runtime_ctx_.stream_handle = reinterpret_cast<int64_t>(stream.raw());
    runtime_ctx_.num_threads   = static_cast<uint32_t>(GetThreadNum());

    struct ClearStreamHandle {
        SpineMlirRuntimeContext & context;

        ~ClearStreamHandle() { context.stream_handle = 0; }
    } clear_stream{ runtime_ctx_ };

    if (!constants_bound_) {
        SPINE_EXPECT(constant_index_map_.empty() || mlir_bind_const_fn_, "MLIR bind_const entry is missing");
        for (const auto & [name, index] : constant_index_map_) {
            const auto * initializer = subgraph_->GetInitializer(name);
            SPINE_EXPECT(initializer && initializer->is_constant, "MLIR constant {} has no immutable source payload",
                         name);
            const auto status =
                mlir_bind_const_fn_(&runtime_ctx_, index, const_cast<char *>(initializer->RawData().data()));
            if (status != SPINE_MLIR_STATUS_OK) {
                return absl::InternalError(
                    fmt::format("MLIR graph {} bind constant {} failed: status {}", GetGraphName(), name, status));
            }
        }
        constants_bound_ = true;
    }

    std::vector<MlirMemref>        input_storage, output_storage;
    std::vector<SpineMLIRMemref *> input_memrefs, output_memrefs;
    input_storage.reserve(runtime_inputs_.size());
    output_storage.reserve(runtime_outputs_.size());
    for (const auto & name : runtime_inputs_) {
        input_storage.emplace_back(Input(name));
        input_memrefs.push_back(&input_storage.back().view);
    }
    for (const auto & name : runtime_outputs_) {
        output_storage.emplace_back(Output(name));
        output_memrefs.push_back(&output_storage.back().view);
    }
    const auto status = mlir_run_fn_(&runtime_ctx_, input_memrefs.data(), static_cast<int64_t>(input_memrefs.size()),
                                     output_memrefs.data(), static_cast<int64_t>(output_memrefs.size()));
    if (status != SPINE_MLIR_STATUS_OK) {
        return absl::InternalError(fmt::format("MLIR graph {} run failed: status {}", GetGraphName(), status));
    }
    return absl::OkStatus();
}

absl::Status SpineMlirGraphExecutor::Predict() {
    if (mlir_options_.epc_sink) {
        return absl::FailedPreconditionError("MLIR EPC export cannot run inference");
    }
    Compile();
    if (!mlir_run_fn_) {
        return absl::FailedPreconditionError("MLIR graph inputs have not been bound");
    }
    for (const auto & name : runtime_inputs_) {
        if (!Input(name).IsPresent()) {
            return absl::FailedPreconditionError("MLIR graph input is absent: " + name);
        }
    }
    spert::Stream stream(GetBackendHandle(), static_cast<uint32_t>(GetThreadNum()));
    if (!stream.raw()) {
        return absl::ResourceExhaustedError("MLIR could not acquire a backend stream");
    }
    const auto start =
        options_.profile ? options_.profile->StartPoint(options_.profile_thread_offset) : core::GetTimeNow();
    const auto status = RunSynchronous(stream);
    if (options_.profile) {
        options_.profile->EndPoint(core::SpineEventCategory::SESSION_EVENT, GetGraphName(), start, {},
                                   options_.profile_thread_offset);
    }
    return status;
}
}  // namespace spacemit::backend
