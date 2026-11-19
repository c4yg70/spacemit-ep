// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "utils/utils.h"

#include "backend/tile_compiler/spine_tile_compiler_toolchain.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "backend/tile_compiler/spine_tile_compiler_emitc_compiler.h"
#include "spine_kernel_ext/inc/spine_kernel_artifacts.h"

namespace spacemit::backend {
namespace {
using Path                          = std::filesystem::path;
constexpr const char * kDeviceMarch = "-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause";
constexpr const char * kRiscvCxx    = "riscv64-unknown-linux-gnu-g++";

std::string FindCompiler(const std::string & name) {
    if (name.find('/') != std::string::npos) {
        if (::access(name.c_str(), X_OK) == 0) {
            return name;
        }
    } else {
        std::istringstream dirs(std::getenv("PATH") ? std::getenv("PATH") : "");
        std::string        dir;
        while (std::getline(dirs, dir, ':')) {
            const auto candidate = (Path(dir.empty() ? "." : dir) / name).string();
            if (::access(candidate.c_str(), X_OK) == 0) {
                return candidate;
            }
        }
    }
    return {};
}

std::vector<std::string> Flags(const std::string & text) {
    std::vector<std::string> result;
    std::string              word;
    char                     quote  = 0;
    bool                     escape = false;
    for (char c : text) {
        if (escape) {
            word += c;
            escape = false;
        } else if (c == '\\' && quote != '\'') {
            escape = true;
        } else if (quote) {
            if (c == quote) {
                quote = 0;
            } else {
                word += c;
            }
        } else if (c == '\'' || c == '"') {
            quote = c;
        } else if (c == ' ' || c == '\t' || c == '\n') {
            if (!word.empty()) {
                result.push_back(word);
                word.clear();
            }
        } else {
            word += c;
        }
    }
    if (quote || escape) {
        throw std::runtime_error("unterminated TileCompiler compiler flag");
    }
    if (!word.empty()) {
        result.push_back(word);
    }
    return result;
}

Path LocateKit(const std::string & override) {
    if (!override.empty()) {
        return Path(override);
    }
    Dl_info location{};
    if (::dladdr(reinterpret_cast<void *>(&ResolveSpineEmitCToolchains), &location) && location.dli_fname) {
        auto dir = std::filesystem::absolute(location.dli_fname).parent_path();
        // Shared-provider layouts may have one extra spacemit_ep directory.
        for (int level = 0; level < 3 && !dir.empty(); ++level, dir = dir.parent_path()) {
            const auto kit = dir / "ccpkg";
            if (std::filesystem::is_regular_file(kit / "lib" / SpineEmitCHostMachine() / "target.txt")) {
                return kit;
            }
        }
    }
    throw std::runtime_error(
        "cannot locate ccpkg relative to loaded compiler; set SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR");
}

SpineEmitCToolchain ReadKit(const Path & root, const std::string & machine) {
    const auto    lib = root / "lib" / machine;
    std::ifstream file(lib / "target.txt");
    std::string   line;
    if (!file) {
        throw std::runtime_error("missing or unsupported TileCompiler kit: " + (lib / "target.txt").string());
    }
    std::map<std::string, std::string> fields;
    while (std::getline(file, line)) {
        const auto space = line.find(' ');
        if (space == std::string::npos || !fields.emplace(line.substr(0, space), line.substr(space + 1)).second) {
            throw std::runtime_error("invalid or duplicate TileCompiler kit record: " + line);
        }
    }
    if (fields.size() != 2 || !fields.count("machine") || !fields.count("kernel_caps")) {
        throw std::runtime_error("TileCompiler target.txt requires only machine and kernel_caps");
    }
    if (fields.at("machine") != machine) {
        throw std::runtime_error("TileCompiler kit machine mismatch");
    }
    SpineEmitCToolchain tc;
    tc.machine     = machine;
    tc.include     = (root / "include").string();
    tc.core_lib    = (lib / "libspacemit_core.so").string();
    tc.kernel_caps = fields.at("kernel_caps");
    std::istringstream caps(tc.kernel_caps);
    std::string        cap;
    bool               has_scalar = false;
    while (std::getline(caps, cap, ',')) {
        uint32_t bit = 0;
        if (cap == "rvv") {
            bit = cinn::backends::kSpeKernelRvv;
        } else if (cap == "ime1") {
            bit = cinn::backends::kSpeKernelIme1;
        } else if (cap == "ime2") {
            bit = cinn::backends::kSpeKernelIme2;
        } else if (cap == "scalar") {
            if (has_scalar) {
                throw std::runtime_error("duplicate kit kernel capability");
            }
            has_scalar = true;
        } else {
            throw std::runtime_error("unknown kit kernel capability: " + cap);
        }
        if (bit && (tc.capabilities & bit)) {
            throw std::runtime_error("duplicate kit kernel capability");
        }
        tc.capabilities |= bit;
    }
    if (!has_scalar) {
        throw std::runtime_error("kit kernel capabilities must include scalar");
    }
    for (const char * header : { "spacemit_ep_core.h", "spacemit_epc_core.h", "spert.hpp", "spert_engine.hpp",
                                 "spe_kernel_data_types.h", "spe_kernel_op_types.h", "dlpack/dlpack.h" }) {
        if (!std::filesystem::is_regular_file(root / "include" / header)) {
            throw std::runtime_error("missing kit header " + (root / "include" / header).string());
        }
    }
    VerifySpineElfMachine(tc.core_lib, machine);
    return tc;
}
}  // namespace

std::string SpineEmitCHostMachine() {
#if defined(__x86_64__)
    return "x86_64";
#elif defined(__riscv) && __riscv_xlen == 64
    return "riscv64";
#else
    throw std::runtime_error("unsupported TileCompiler host machine");
#endif
}

std::string RunSpineCompiler(const SpineEmitCToolchain & tc, const std::vector<std::string> & args) {
    std::vector<std::string> words{ tc.compiler };
    const auto               flags = Flags(tc.march);
    words.insert(words.end(), flags.begin(), flags.end());
    words.insert(words.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & word : words) {
        argv.push_back(word.data());
    }
    argv.push_back(nullptr);
    int output[2];
    if (::pipe(output)) {
        throw std::runtime_error("cannot create compiler output pipe");
    }
    const pid_t child = ::fork();
    if (child < 0) {
        ::close(output[0]);
        ::close(output[1]);
        throw std::runtime_error("cannot start compiler");
    }
    if (child == 0) {
        ::close(output[0]);
        ::dup2(output[1], STDOUT_FILENO);
        ::close(output[1]);
        ::execvp(argv[0], argv.data());
        _exit(127);
    }
    ::close(output[1]);
    std::string result;
    char        buffer[4096];
    for (;;) {
        const auto count = ::read(output[0], buffer, sizeof(buffer));
        if (count > 0) {
            result.append(buffer, static_cast<size_t>(count));
        } else if (count < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    ::close(output[0]);
    int   status = 0;
    pid_t waited;
    do {
        waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("TileCompiler compiler failed: " + tc.compiler +
                                 (args.empty() ? "" : " " + args.back()));
    }
    return result;
}

void VerifySpineElfMachine(const Path & path, const std::string & machine) {
    std::ifstream                 in(path, std::ios::binary);
    std::array<unsigned char, 20> elf{};
    in.read(reinterpret_cast<char *>(elf.data()), elf.size());
    const unsigned expected = machine == "x86_64" ? 62 : machine == "riscv64" ? 243 : 0;
    if (!in || !expected || elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F' || elf[4] != 2 ||
        elf[5] != 1 || (elf[18] | (unsigned(elf[19]) << 8)) != expected) {
        throw std::runtime_error("TileCompiler ELF machine mismatch (expected " + machine + "): " + path.string());
    }
}

SpineEmitCToolchains ResolveSpineEmitCToolchains(const SpineEmitCCompileOptions & options) {
    const auto host_machine   = SpineEmitCHostMachine();
    const auto output_machine = options.split_units && host_machine == "x86_64" ? "riscv64" : host_machine;
    const auto root           = LocateKit(options.ccpkg_dir);
    const auto host           = ReadKit(root, host_machine);
    const auto device         = ReadKit(root, output_machine);
    if (host.capabilities != cinn::backends::NativeSpeKernelCapabilities()) {
        throw std::runtime_error("host kit and loaded host core capabilities do not match");
    }
    SpineEmitCToolchains result{ host, device, host_machine != output_machine };
    // On rv64 an explicit device compiler also compiles host Init. It must
    // not require an additional native compiler on PATH.
    if (host_machine != "riscv64" || options.cxx_override.empty()) {
        result.host.compiler = FindCompiler("g++");
        if (result.host.compiler.empty()) {
            result.host.compiler = FindCompiler("clang++");
        }
        if (result.host.compiler.empty()) {
            throw std::runtime_error("TileCompiler needs a host g++ or clang++ on PATH");
        }
    }
    result.host.march = host_machine == "riscv64" ? kDeviceMarch : "";
    if (!options.cxx_override.empty()) {
        result.device.compiler = FindCompiler(options.cxx_override);
    } else if (!result.cross) {
        result.device.compiler = result.host.compiler;
    } else {
        if (const char * root_path = std::getenv("RISCV_ROOT_PATH")) {
            result.device.compiler = FindCompiler((Path(root_path) / "bin" / kRiscvCxx).string());
        }
        if (result.device.compiler.empty()) {
            result.device.compiler = FindCompiler(kRiscvCxx);
        }
    }
    if (result.device.compiler.empty()) {
        throw std::runtime_error(
            "device compiler not found; set SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX or RISCV_ROOT_PATH");
    }
    if (host_machine == "riscv64") {
        result.host.compiler = result.device.compiler;
    }
    result.device.march = output_machine == "riscv64" ? kDeviceMarch : "";
    if (!options.march_override.empty()) {
        result.device.march = options.march_override;
    }
    for (const auto * tc : { &result.host, &result.device }) {
        const auto triple = RunSpineCompiler(*tc, { "-dumpmachine" });
        if (triple.rfind(tc->machine, 0) != 0) {
            throw std::runtime_error("compiler output architecture is incompatible with mode: expected " + tc->machine +
                                     ", got " + triple);
        }
    }
    return result;
}
}  // namespace spacemit::backend
