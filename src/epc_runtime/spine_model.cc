// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "core/memory.h"
#include "core/sha256.h"
#include "core/spine_exception.h"
#include "epc_runtime/spine_epc_format.h"
#include "epc_runtime/spine_epc_safetensors.h"
#include "epc_runtime/spine_model_state.h"
#include "epc_runtime/spine_run_context.h"

namespace spacemit::epc {

using spacemit::core::SpineMemref;

namespace {

std::string JoinPath(const std::string & dir, std::string_view name) {
    if (!dir.empty() && dir.back() == '/') {
        return dir + std::string(name);
    }
    return dir + "/" + std::string(name);
}

std::string ReadWholeFile(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        SPINE_THROW_EX("cannot open {}: {}", path, std::strerror(errno));
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    if (file.bad()) {
        SPINE_THROW_EX("cannot read {}: {}", path, std::strerror(errno));
    }
    return contents.str();
}

// Hashes a file without holding it in memory. The region DSO is tens of
// megabytes, so a whole-file buffer here would be a needless spike.
std::string Sha256OfFile(const std::string & path, uint64_t * size_out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        SPINE_THROW_EX("cannot open {}: {}", path, std::strerror(errno));
    }
    ::spacemit::core::Sha256 hasher;
    std::vector<char>        chunk(1u << 20);
    uint64_t                 total = 0;
    while (file) {
        file.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const auto got = static_cast<size_t>(file.gcount());
        if (got == 0) {
            break;
        }
        hasher.Update(chunk.data(), got);
        total += got;
    }
    if (file.bad()) {
        SPINE_THROW_EX("cannot read {}: {}", path, std::strerror(errno));
    }
    uint8_t digest[32];
    hasher.Final(digest);

    static const char kHexDigits[] = "0123456789abcdef";
    std::string       hex;
    hex.reserve(64);
    for (const uint8_t byte : digest) {
        hex.push_back(kHexDigits[byte >> 4]);
        hex.push_back(kHexDigits[byte & 0x0F]);
    }
    if (size_out != nullptr) {
        *size_out = total;
    }
    return hex;
}

// Retain one file descriptor through structural checks and data reads, so a
// path replacement cannot pair a checked header with a different file's data.
struct WeightsFile {
    int fd;

    explicit WeightsFile(const std::string & path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) {
            SPINE_THROW_EX("cannot open {}: {}", path, std::strerror(errno));
        }
    }

    ~WeightsFile() { ::close(fd); }

    WeightsFile(const WeightsFile &)             = delete;
    WeightsFile & operator=(const WeightsFile &) = delete;

    void Read(void * buffer, size_t bytes, uint64_t offset) const {
        auto * output = static_cast<unsigned char *>(buffer);
        while (bytes != 0) {
            const auto n = ::pread(fd, output, std::min<size_t>(bytes, 1u << 20), static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                SPINE_THROW_EX("cannot read weights.safetensors: truncated or unreadable file");
            }
            output += n;
            bytes -= static_cast<size_t>(n);
            offset += static_cast<uint64_t>(n);
        }
    }
};

// The generated unit exports one entry point per role, each suffixed with the
// region's hex id. A missing symbol and a version mismatch are different
// problems and get different messages.
template <typename Fn> Fn Resolve(void * handle, const std::string & name) {
    ::dlerror();
    void *       symbol = ::dlsym(handle, name.c_str());
    const char * error  = ::dlerror();
    if (error != nullptr) {
        SPINE_THROW_EX("{} does not export {}: {}", "model.so", name, error);
    }
    if (symbol == nullptr) {
        SPINE_THROW_EX("model.so exports {} as a null symbol", name);
    }
    return reinterpret_cast<Fn>(symbol);
}

}  // namespace

SpineMemref SpineTensorDesc::View(void * base) const {
    SpineMemref memref{};
    memref.base     = base;
    memref.shape    = shape.empty() ? nullptr : shape.data();
    memref.strides  = strides_bytes.empty() ? nullptr : strides_bytes.data();
    memref.rank     = rank;
    memref.dtype    = dtype;
    memref.reserved = 0;
    return memref;
}

SpineModel::SpineModel(std::shared_ptr<detail::SpineModelState> state) : state_(std::move(state)) {}

SpineModel::~SpineModel() = default;

const std::string & SpineModel::BundleDir() const {
    return state_->bundle_dir;
}

const std::vector<SpineTensorDesc> & SpineModel::Inputs() const {
    return state_->manifest.inputs;
}

const std::vector<SpineTensorDesc> & SpineModel::Outputs() const {
    return state_->manifest.outputs;
}

uint32_t SpineModel::GridSize() const {
    return state_->manifest.grid_size;
}

int64_t SpineModel::SiteCount() const {
    return state_->manifest.site_count;
}

size_t SpineModel::ForwardArenaBytes() const {
    return static_cast<size_t>(state_->manifest.forward_arena_bytes);
}

bool SpineModel::ConcurrencySupported(std::string * reason) const {
    if (reason != nullptr) {
        *reason = state_->concurrency_reason;
    }
    return state_->concurrency_supported;
}

std::string SpineModel::TargetSummary() const {
    const auto &       manifest = state_->manifest;
    std::ostringstream summary;
    summary << "bundle arch=" << manifest.target_core_arch << " arch_info=0x" << std::hex << manifest.target_arch_info
            << std::dec << " grid=" << manifest.grid_size << " scratch=" << manifest.scratch_bytes
            << " built_with_ep=" << manifest.ep_version << " kernel_caps=" << manifest.kernel_caps
            << " march=" << manifest.march << " weights_digest="
            << (manifest.weights_file.empty() ? "absent" : (state_->weights_digest_verified ? "verified" : "skipped"));
    return summary.str();
}

bool SpineModel::WeightsDigestVerified() const {
    return state_->weights_digest_verified;
}

std::unique_ptr<SpineRunContext> SpineModel::CreateRunContext(const SpineRunOptions & options) {
    return std::unique_ptr<SpineRunContext>(new SpineRunContext(state_, options));
}

std::shared_ptr<SpineModel> SpineModel::Load(const std::string & bundle_dir, const SpineModelOptions & options) {
    if (options.weights_verification != SpineWeightsVerification::kVerifyFull &&
        options.weights_verification != SpineWeightsVerification::kSkipWeights) {
        SPINE_THROW_EX("unknown weights verification policy");
    }
    auto state        = std::make_shared<detail::SpineModelState>();
    state->bundle_dir = bundle_dir;
    state->options    = options;

    const std::string manifest_path = JoinPath(bundle_dir, kManifestFileName);
    state->manifest                 = ParseSpineEpcManifest(ReadWholeFile(manifest_path));

    const std::string dso_path   = JoinPath(bundle_dir, state->manifest.dso_file);
    uint64_t          dso_bytes  = 0;
    const std::string dso_digest = Sha256OfFile(dso_path, &dso_bytes);
    if (dso_digest != state->manifest.dso_sha256) {
        SPINE_THROW_EX("{} does not match the manifest: expected sha256 {}, got {}", dso_path,
                       state->manifest.dso_sha256, dso_digest);
    }

    // The backend is the process default, exactly as the EP selects it. Asking
    // spert for the manifest's arch by name would resolve on a host with no SoC
    // at all (the platform descriptors are static), so it cannot be the signal
    // for "this is a real board"; the arch check below is what catches a genuine
    // mismatch.
    state->backend = spert::default_backend();
    if (!state->backend.valid()) {
        SPINE_THROW_EX("no spert backend is available in this process");
    }
    const spert::BackendInfo backend_info  = spert::backend_info(state->backend);
    // The low 16 bits of SpineArchInfoDef are the SpineCoreArchID, which is the
    // same integer the backend reports -- comparing the two is a direct
    // comparison of the value the bundle was built for against what this process
    // resolved.
    const auto               expected_arch = static_cast<int64_t>(state->manifest.target_arch_info & 0xFFFFu);
    if (backend_info.core_arch_id != expected_arch) {
        SPINE_THROW_EX("bundle targets {} (core arch id {}) but the backend reports {}",
                       state->manifest.target_core_arch, expected_arch, backend_info.core_arch_id);
    }
    if (backend_info.shared_mem_size < state->manifest.scratch_bytes) {
        SPINE_THROW_EX("bundle needs {} bytes of per-worker scratch but the backend offers {}",
                       state->manifest.scratch_bytes, backend_info.shared_mem_size);
    }

    // Constant arena. A zero-constant bundle has no file at all, which is a
    // distinct case from a file of length zero: there is nothing to map and the
    // constant table is legitimately empty.
    if (!state->manifest.weights_file.empty()) {
        const std::string weights_path = JoinPath(bundle_dir, state->manifest.weights_file);
        const size_t      arena_bytes  = static_cast<size_t>(state->manifest.constant_arena_bytes);
        WeightsFile       file(weights_path);
        struct stat       status{};
        if (::fstat(file.fd, &status) != 0 || status.st_size < 8 ||
            static_cast<uint64_t>(status.st_size) > std::numeric_limits<size_t>::max()) {
            SPINE_THROW_EX("weights.safetensors has an invalid file size");
        }
        const auto  file_bytes = static_cast<size_t>(status.st_size);
        std::string prefix(8, '\0');
        file.Read(prefix.data(), 8, 0);
        uint64_t n = 0;
        for (size_t i = 0; i < 8; ++i) {
            n |= uint64_t(static_cast<unsigned char>(prefix[i])) << (8 * i);
        }
        if (n == 0 || n > kSafetensorsMaxHeaderBytes || n > file_bytes - 8) {
            SPINE_THROW_EX("weights.safetensors header length is invalid or exceeds the 1 MiB limit");
        }
        prefix.resize(8 + static_cast<size_t>(n));
        file.Read(prefix.data() + 8, static_cast<size_t>(n), 8);
        ValidateSpineSafetensorsHeader(prefix.substr(8), file_bytes, arena_bytes);
        if (!options.copy_weights) {
            void * mapped = ::mmap(nullptr, file_bytes, PROT_READ, MAP_PRIVATE, file.fd, 0);
            if (mapped == MAP_FAILED) {
                SPINE_THROW_EX("cannot map {}: {}", weights_path, std::strerror(errno));
            }
            state->weights_mapping       = mapped;
            state->weights_mapping_bytes = file_bytes;
            state->weights_base          = static_cast<const unsigned char *>(mapped) + prefix.size();
        } else {
            auto * copy = static_cast<unsigned char *>(core::Alloc(static_cast<int64_t>(arena_bytes), 0));
            if (copy == nullptr) {
                SPINE_THROW_EX("cannot allocate {} bytes for the constant arena", arena_bytes);
            }
            state->weights_base = copy;  // Own before a fallible read, including its exception path.
            file.Read(copy, arena_bytes, prefix.size());
        }
        state->weights_bytes = arena_bytes;
        if (options.weights_verification == SpineWeightsVerification::kVerifyFull) {
            const auto digest = state->weights_mapping != nullptr ?
                                    core::Sha256Hex(state->weights_mapping, file_bytes) :
                                    SpineWeightsDigest(prefix, state->weights_base, arena_bytes);
            if (digest != state->manifest.weights_sha256) {
                SPINE_THROW_EX("{} does not match the manifest: expected sha256 {}, got {}", weights_path,
                               state->manifest.weights_sha256, digest);
            }
            state->weights_digest_verified = true;
        }
    }

    state->dso_handle = ::dlopen(dso_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (state->dso_handle == nullptr) {
        const char * error = ::dlerror();
        SPINE_THROW_EX("cannot load {}: {}", dso_path, error != nullptr ? error : "unknown loader error");
    }

    const auto & manifest          = state->manifest;
    state->symbols.abi_version     = Resolve<uint32_t (*)()>(state->dso_handle, manifest.AbiVersionSymbol());
    state->symbols.forward_prepare = Resolve<int32_t (*)(void *)>(state->dso_handle, manifest.ForwardPrepareSymbol());
    state->symbols.forward = Resolve<int32_t (*)(void *, const void * const *, int64_t, void * const *, int64_t)>(
        state->dso_handle, manifest.ForwardSymbol());

    const uint32_t produced_abi = state->symbols.abi_version();
    if (produced_abi != manifest.runtime_abi) {
        SPINE_THROW_EX("{} was compiled for runtime ABI {} but the manifest declares {}", dso_path, produced_abi,
                       manifest.runtime_abi);
    }

    // Publish the borrowed constant table. This is the one thing the skipped Init
    // would have produced that is not per-context: every entry points into the
    // shared, read-only arena, and nothing here is copied per run.
    state->constant_buffer.resize(manifest.constants.size());
    for (const auto & view : manifest.constants) {
        state->constant_buffer[static_cast<size_t>(view.index)] =
            const_cast<unsigned char *>(state->weights_base) + view.offset;
    }

    // Concurrency admission, decided once. Whether two grants to this process
    // can be assumed disjoint is not observable through spert's public API, so
    // the runtime admits concurrency only when the facts that make it likely are
    // all present, and enforces serialization otherwise.
    std::string forbid_reason;
    if (!detail::SpacemitSocPresent()) {
        state->concurrency_supported = false;
        state->concurrency_reason =
            "no SpacemiT SoC is visible in this process, so spert would use the generic backend, whose grants "
            "overlap";
    } else if (detail::ArbiterForbidsConcurrency(&forbid_reason)) {
        state->concurrency_supported = false;
        state->concurrency_reason    = forbid_reason;
    } else if (backend_info.num_cores < manifest.grid_size) {
        state->concurrency_supported = false;
        state->concurrency_reason =
            "the backend exposes " + std::to_string(backend_info.num_cores) + " cores, fewer than the bundle's grid";
    } else {
        state->concurrency_supported = true;
        state->concurrency_reason    = "strict arbiter on a " + std::to_string(backend_info.num_cores) +
                                    "-core SpacemiT backend with an exclusive grant";
    }

    return std::shared_ptr<SpineModel>(new SpineModel(std::move(state)));
}

}  // namespace spacemit::epc
