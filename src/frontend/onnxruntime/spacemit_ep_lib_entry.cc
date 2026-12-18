// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Standard ONNX Runtime plugin EP entry points and OrtEpFactory implementation.
//
// ONNX Runtime loads this library through OrtApi::RegisterExecutionProviderLibrary, which
// calls CreateEpFactories below. The factory reports the devices this EP can serve and
// creates OrtEp instances for them.

#include "utils/utils.h"

#include <onnxruntime_c_api.h>

#include "core/core.h"
#include "core/env.h"
#include "frontend/onnxruntime/spacemit_ep.h"
#include "frontend/onnxruntime/spacemit_provider_factory_creator.h"

#if defined(_WIN32)
#define SPACEMIT_EXPORT_SYMBOL __declspec(dllexport)
#else
#define SPACEMIT_EXPORT_SYMBOL __attribute__((visibility("default")))
#endif

namespace onnxruntime {
namespace spacemit {

/// Lowercases a string the same way ONNX Runtime does for provider option prefixes.
inline std::string LowercaseString(const char * s) {
    std::string out{ s != nullptr ? s : "" };
    for (char & ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

/// OrtEpFactory implementation for the SpacemiT EP.
class SpacemitEpFactory : public OrtEpFactory {
  public:
    SpacemitEpFactory(const OrtApi & ort_api, const OrtEpApi & ep_api) :
        // Value-initialize the base struct so every unset vtable slot is nullptr rather
        // than garbage. ONNX Runtime calls several of them while registering a library.
        OrtEpFactory{},
        ort_api_(ort_api),
        ep_api_(ep_api) {
        ort_version_supported = ORT_API_VERSION;

        GetName             = GetNameImpl;
        GetVendor           = GetVendorImpl;
        GetVendorId         = GetVendorIdImpl;
        GetVersion          = GetVersionImpl;
        GetSupportedDevices = GetSupportedDevicesImpl;
        CreateEp            = CreateEpImpl;
        ReleaseEp           = ReleaseEpImpl;

        // Use ORT's CPU allocator without advertising a separate memory device. ORT calls
        // CreateDataTransfer during registration even when the EP needs no custom transfer.
        CreateDataTransfer = CreateDataTransferImpl;
        IsStreamAware      = IsStreamAwareImpl;
    }

    ~SpacemitEpFactory() = default;

    const OrtApi & GetOrtApi() const { return ort_api_; }

    const OrtEpApi & GetEpApi() const { return ep_api_; }

  private:
    static const char * ORT_API_CALL GetNameImpl(const OrtEpFactory * this_ptr) noexcept {
        (void) this_ptr;
        return "SpacemiTExecutionProvider";
    }

    static const char * ORT_API_CALL GetVendorImpl(const OrtEpFactory * this_ptr) noexcept {
        (void) this_ptr;
        return "SpacemiT";
    }

    static uint32_t ORT_API_CALL GetVendorIdImpl(const OrtEpFactory * this_ptr) noexcept {
        (void) this_ptr;
        return 0x710;
    }

    static const char * ORT_API_CALL GetVersionImpl(const OrtEpFactory * this_ptr) noexcept {
        (void) this_ptr;
        return SPACEMIT_EP_VERSION;
    }

    /// Advertises the host CPU device. The EP executes ONNX nodes on the SpacemiT CPU
    /// through SpeRT, so the generic CPU device is the correct match.
    static OrtStatus * ORT_API_CALL GetSupportedDevicesImpl(OrtEpFactory *                    this_ptr,
                                                            const OrtHardwareDevice * const * hw_devices,
                                                            size_t                            num_devices,
                                                            OrtEpDevice **                    ep_devices,
                                                            size_t                            max_ep_devices,
                                                            size_t * p_num_ep_devices) noexcept {
        auto *   factory        = static_cast<SpacemitEpFactory *>(this_ptr);
        size_t & num_ep_devices = *p_num_ep_devices;
        num_ep_devices          = 0;

        for (size_t i = 0; i < num_devices && num_ep_devices < max_ep_devices; ++i) {
            const OrtHardwareDevice & device = *hw_devices[i];
            if (factory->ort_api_.HardwareDevice_Type(&device) != OrtHardwareDeviceType_CPU) {
                continue;
            }

            std::string intra_thread_num;
            try {
                intra_thread_num = std::to_string(spert::backend_info(spert::default_backend()).num_cores);
            } catch (const std::exception & e) {
                return factory->ort_api_.CreateStatus(ORT_FAIL, e.what());
            } catch (...) {
                return factory->ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: failed to query SpeRT backend cores");
            }

            OrtKeyValuePairs * ep_metadata = nullptr;
            OrtKeyValuePairs * ep_options  = nullptr;
            factory->ort_api_.CreateKeyValuePairs(&ep_metadata);
            factory->ort_api_.CreateKeyValuePairs(&ep_options);
            factory->ort_api_.AddKeyValuePair(ep_metadata, "supported_devices", "SpacemiT CPU");
            factory->ort_api_.AddKeyValuePair(ep_options, ::spacemit::core::SPACEMIT_EP_INTER_THREAD_NUM, "1");
            factory->ort_api_.AddKeyValuePair(ep_options, ::spacemit::core::SPACEMIT_EP_INTRA_THREAD_NUM,
                                              intra_thread_num.c_str());

            OrtEpDevice * ep_device = nullptr;
            OrtStatus *   status =
                factory->ep_api_.CreateEpDevice(this_ptr, &device, ep_metadata, ep_options, &ep_device);

            factory->ort_api_.ReleaseKeyValuePairs(ep_metadata);
            factory->ort_api_.ReleaseKeyValuePairs(ep_options);

            if (status != nullptr) {
                return status;
            }

            ep_devices[num_ep_devices++] = ep_device;
        }

        return nullptr;
    }

    static OrtStatus * ORT_API_CALL CreateEpImpl(OrtEpFactory * this_ptr,
                                                 const OrtHardwareDevice * const * /*devices*/,
                                                 const OrtKeyValuePairs * const * /*ep_metadata*/,
                                                 size_t                    num_devices,
                                                 const OrtSessionOptions * session_options,
                                                 const OrtLogger * /*logger*/,
                                                 OrtEp ** ep) noexcept {
        auto * factory = static_cast<SpacemitEpFactory *>(this_ptr);
        *ep            = nullptr;

        if (num_devices != 1) {
            return factory->ort_api_.CreateStatus(ORT_INVALID_ARGUMENT,
                                                  "SpacemiT EP only supports selection for one device.");
        }

        try {
            // The provider options are applied to the session options before this call, so read
            // them back through the public config-entry API.
            OrtKeyValuePairs * entries = nullptr;
            if (OrtStatus * status = factory->ort_api_.GetSessionOptionsConfigEntries(session_options, &entries);
                status != nullptr) {
                return status;
            }
            std::unique_ptr<OrtKeyValuePairs, decltype(factory->ort_api_.ReleaseKeyValuePairs)> entries_guard(
                entries, factory->ort_api_.ReleaseKeyValuePairs);

            // ONNX Runtime stores EP options in the session config with the prefix
            // "ep.<lowercase ep name>." (see OrtSessionOptions::GetProviderOptionPrefix),
            // so strip it to recover the keys the caller passed in.
            static const std::string kPrefix = std::string("ep.") + LowercaseString(GetNameImpl(this_ptr)) + ".";

            std::unordered_map<std::string, std::string> options;
            if (entries != nullptr) {
                const char * const * keys        = nullptr;
                const char * const * values      = nullptr;
                size_t               num_entries = 0;
                factory->ort_api_.GetKeyValuePairs(entries, &keys, &values, &num_entries);
                for (size_t i = 0; i < num_entries; ++i) {
                    if (keys[i] == nullptr || values[i] == nullptr) {
                        continue;
                    }
                    const std::string key{ keys[i] };
                    if (key.compare(0, kPrefix.size(), kPrefix) != 0) {
                        continue;
                    }
                    options.emplace(key.substr(kPrefix.size()), values[i]);
                }
            }

            auto info     = SpaceMITProviderFactoryCreator::Create(options);
            auto instance = std::make_unique<SpacemitEp>(factory->ort_api_, factory->ep_api_, info);
            *ep           = instance.release();
            return nullptr;
        } catch (const std::exception & e) {
            return factory->ort_api_.CreateStatus(ORT_FAIL, e.what());
        } catch (...) {
            return factory->ort_api_.CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in CreateEp");
        }
    }

    /// The EP allocates through ONNX Runtime's CPU allocator, so it needs no data transfer
    /// implementation of its own. This must be a real function: ORT calls it while
    /// registering the library.
    static OrtStatus * ORT_API_CALL CreateDataTransferImpl(OrtEpFactory * /*this_ptr*/,
                                                           OrtDataTransferImpl ** data_transfer) noexcept {
        *data_transfer = nullptr;
        return nullptr;
    }

    static bool ORT_API_CALL IsStreamAwareImpl(const OrtEpFactory * /*this_ptr*/) noexcept { return false; }

    static void ORT_API_CALL ReleaseEpImpl(OrtEpFactory * /*this_ptr*/, OrtEp * ep) noexcept {
        auto * instance = static_cast<SpacemitEp *>(ep);
        if (instance == nullptr) {
            return;
        }
        delete instance;
    }

    const OrtApi &   ort_api_;
    const OrtEpApi & ep_api_;
};

}  // namespace spacemit
}  // namespace onnxruntime

extern "C" {

/// Called by OrtApi::RegisterExecutionProviderLibrary. Must export one or more factories.
SPACEMIT_EXPORT_SYMBOL OrtStatus * CreateEpFactories(const char * /*registration_name*/,
                                                     const OrtApiBase * ort_api_base,
                                                     const OrtLogger * /*default_logger*/,
                                                     OrtEpFactory ** factories,
                                                     size_t          max_factories,
                                                     size_t *        num_factories) {
    *num_factories         = 0;
    const OrtApi * ort_api = ort_api_base->GetApi(ORT_API_VERSION);
    if (ort_api == nullptr) {
        // CreateStatus is part of the original stable C API, so an older runtime can
        // still report the unsupported plugin ABI instead of accepting zero factories.
        return ort_api_base->GetApi(1)->CreateStatus(ORT_FAIL, "SpacemiT EP requires a newer ONNX Runtime API");
    }
    const OrtEpApi * ep_api = ort_api->GetEpApi();
    if (ep_api == nullptr) {
        return ort_api->CreateStatus(ORT_FAIL, "ONNX Runtime does not expose the plugin EP API");
    }

    if (max_factories < 1) {
        return ort_api->CreateStatus(ORT_INVALID_ARGUMENT, "Not enough space to return EP factory. Need at least one.");
    }

    try {
        auto factory   = std::make_unique<onnxruntime::spacemit::SpacemitEpFactory>(*ort_api, *ep_api);
        factories[0]   = factory.release();
        *num_factories = 1;
        return nullptr;
    } catch (const std::exception & e) {
        return ort_api->CreateStatus(ORT_FAIL, e.what());
    } catch (...) {
        return ort_api->CreateStatus(ORT_EP_FAIL, "SpacemiT-EP: unknown exception in CreateEpFactories");
    }
}

/// Called by ONNX Runtime when the library is unregistered.
SPACEMIT_EXPORT_SYMBOL OrtStatus * ReleaseEpFactory(OrtEpFactory * factory) {
    delete static_cast<onnxruntime::spacemit::SpacemitEpFactory *>(factory);
    return nullptr;
}

}  // extern "C"
