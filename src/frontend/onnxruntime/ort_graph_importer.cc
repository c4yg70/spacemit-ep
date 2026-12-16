// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "frontend/onnxruntime/ort_graph_importer.h"

namespace onnxruntime::spacemit::frontend {
namespace {

void Check(const OrtApi & api, OrtStatus * status) {
    if (status) {
        const std::string message = api.GetErrorMessage(status);
        api.ReleaseStatus(status);
        SPINE_THROW_EX("{}", message);
    }
}

void ReadTensorValue(const OrtApi &                    api,
                     const OrtValue &                  value,
                     ONNX_NAMESPACE::TensorProto &     result,
                     std::optional<std::string_view> * borrow = nullptr) {
    OrtTensorTypeAndShapeInfo * info = nullptr;
    Check(api, api.GetTensorTypeAndShape(&value, &info));
    auto release = [&api](OrtTensorTypeAndShapeInfo * ptr) {
        api.ReleaseTensorTypeAndShapeInfo(ptr);
    };
    std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(release)> owner(info, release);
    ONNXTensorElementDataType                                     type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    Check(api, api.GetTensorElementType(info, &type));
    result.set_data_type(type);
    size_t rank = 0;
    Check(api, api.GetDimensionsCount(info, &rank));
    ::spacemit::core::SpineDims dims(rank);
    if (rank) {
        Check(api, api.GetDimensions(info, dims.data(), rank));
    }
    for (const auto dim : dims) {
        if (dim < 0) {
            SPINE_THROW_EX("Initializer has a negative dimension");
        }
        result.add_dims(dim);
    }
    if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING) {
        size_t count = 0, bytes = 0;
        Check(api, api.GetTensorShapeElementCount(info, &count));
        Check(api, api.GetStringTensorDataLength(&value, &bytes));
        std::string         data(bytes, '\0');
        std::vector<size_t> offsets(count);
        Check(api, api.GetStringTensorContent(&value, data.data(), bytes, offsets.data(), count));
        for (size_t i = 0; i < count; ++i) {
            const size_t end = i + 1 < count ? offsets[i + 1] : bytes;
            if (offsets[i] > end || end > bytes) {
                SPINE_THROW_EX("Invalid string tensor offsets");
            }
            result.add_string_data(data.substr(offsets[i], end - offsets[i]));
        }
        return;
    }
    size_t bytes = 0;
    Check(api, api.GetTensorSizeInBytes(&value, &bytes));
    if (bytes == 0) {
        result.set_raw_data("");
        return;
    }
    const void * data = nullptr;
    Check(api, api.GetTensorData(&value, &data));
    if (!data) {
        SPINE_THROW_EX("Nonempty initializer has no tensor data");
    }
    if (borrow) {
        // External initializers can start at an arbitrary file offset.
        // Typed native kernels require at least natural element alignment.
        size_t count = 0;
        Check(api, api.GetTensorShapeElementCount(info, &count));
        if (count && bytes % count == 0 && reinterpret_cast<uintptr_t>(data) % (bytes / count) == 0) {
            *borrow = std::string_view(static_cast<const char *>(data), bytes);
            return;
        }
    }
    result.set_raw_data(data, bytes);
}

ONNX_NAMESPACE::TypeProto ReadType(const OrtApi & api, const OrtValueInfo & value) {
    const OrtTypeInfo * info = nullptr;
    Check(api, api.GetValueInfoTypeInfo(&value, &info));
    ONNX_NAMESPACE::TypeProto result;
    if (!info) {
        return result;
    }
    ONNXType type = ONNX_TYPE_UNKNOWN;
    Check(api, api.GetOnnxTypeFromTypeInfo(info, &type));
    if (type != ONNX_TYPE_TENSOR) {
        // These values are not executable by Spine. Preserve their kind so
        // capability rejects them without pretending they are float tensors.
        if (type == ONNX_TYPE_SEQUENCE) {
            result.mutable_sequence_type();
        }
        if (type == ONNX_TYPE_MAP) {
            result.mutable_map_type();
        }
        if (type == ONNX_TYPE_OPTIONAL) {
            result.mutable_optional_type();
        }
        if (type == ONNX_TYPE_SPARSETENSOR) {
            result.mutable_sparse_tensor_type();
        }
        return result;
    }
    const OrtTensorTypeAndShapeInfo * tensor_info = nullptr;
    Check(api, api.CastTypeInfoToTensorInfo(info, &tensor_info));
    if (!tensor_info) {
        SPINE_THROW_EX("Tensor value has no tensor type information");
    }
    ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    Check(api, api.GetTensorElementType(tensor_info, &element_type));
    auto * tensor = result.mutable_tensor_type();
    tensor->set_elem_type(element_type);
    if (!api.TensorTypeAndShape_HasShape(tensor_info)) {
        return result;
    }
    auto * shape = tensor->mutable_shape();
    size_t rank  = 0;
    Check(api, api.GetDimensionsCount(tensor_info, &rank));
    ::spacemit::core::SpineDims dims(rank);
    std::vector<const char *>   symbols(rank, nullptr);
    if (rank) {
        Check(api, api.GetDimensions(tensor_info, dims.data(), rank));
        Check(api, api.GetSymbolicDimensions(tensor_info, symbols.data(), rank));
    }
    for (size_t i = 0; i < rank; ++i) {
        auto * dim = shape->add_dim();
        if (dims[i] >= 0) {
            dim->set_dim_value(dims[i]);
        } else if (symbols[i] && symbols[i][0] != '\0') {
            dim->set_dim_param(symbols[i]);
        }
    }
    return result;
}

ONNX_NAMESPACE::TypeProto MergeType(const ONNX_NAMESPACE::TypeProto & old_type,
                                    ONNX_NAMESPACE::TypeProto         incoming,
                                    const std::string &               name) {
    if (old_type.value_case() == ONNX_NAMESPACE::TypeProto::VALUE_NOT_SET) {
        return incoming;
    }
    if (incoming.value_case() == ONNX_NAMESPACE::TypeProto::VALUE_NOT_SET) {
        return old_type;
    }
    const auto fail = [&name]() {
        SPINE_THROW_EX("Conflicting type or shape for value {}", name);
    };
    if (old_type.value_case() != incoming.value_case()) {
        fail();
    }
    if (!old_type.has_tensor_type()) {
        return old_type;
    }
    const auto & previous = old_type.tensor_type();
    auto *       next     = incoming.mutable_tensor_type();
    if (previous.elem_type() && next->elem_type() && previous.elem_type() != next->elem_type()) {
        fail();
    }
    if (!next->elem_type()) {
        next->set_elem_type(previous.elem_type());
    }
    if (!next->has_shape()) {
        if (previous.has_shape()) {
            *next->mutable_shape() = previous.shape();
        }
        return incoming;
    }
    if (!previous.has_shape()) {
        return incoming;
    }
    if (previous.shape().dim_size() != next->shape().dim_size()) {
        fail();
    }
    for (int i = 0; i < previous.shape().dim_size(); ++i) {
        const auto & before = previous.shape().dim(i);
        auto *       after  = next->mutable_shape()->mutable_dim(i);
        if (before.has_dim_value() && after->has_dim_value() && before.dim_value() != after->dim_value()) {
            fail();
        }
        if (before.has_dim_param() && after->has_dim_param() && before.dim_param() != after->dim_param()) {
            fail();
        }
        if (before.has_dim_value() || (!after->has_dim_value() && !after->has_dim_param())) {
            *after = before;
        }
    }
    return incoming;
}

::spacemit::framework::SpineGraph::InitializerReader DeferredReader(const OrtApi &                    api,
                                                                    const OrtValueInfo *              value,
                                                                    const std::string &               name,
                                                                    const ONNX_NAMESPACE::TypeProto & declared) {
    auto cache = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    return [&api, value, name, declared, cache]() {
        if (!cache->has_data_type()) {
            const OrtValue * source = nullptr;
            Check(api, api.ValueInfo_GetInitializerValue(value, &source));
            SPINE_EXPECT(source, "Missing initializer {}", name);
            ONNX_NAMESPACE::TensorProto data;
            data.set_name(name);
            ReadTensorValue(api, *source, data);
            const auto & type = declared.tensor_type();
            SPINE_EXPECT(data.data_type() == type.elem_type() && data.dims_size() == type.shape().dim_size(),
                         "Conflicting initializer declaration for {}", name);
            for (int i = 0; i < data.dims_size(); ++i) {
                SPINE_EXPECT(data.dims(i) == type.shape().dim(i).dim_value(),
                             "Conflicting initializer dimension for {}", name);
            }
            cache->Swap(&data);
        }
        return cache.get();
    };
}

std::string TakeErrorMessage(const OrtApi & api, OrtStatus * status) {
    if (status == nullptr) {
        return {};
    }
    std::string message = api.GetErrorMessage(status);
    api.ReleaseStatus(status);
    return message;
}

/// Reads an OrtOpAttr into an ONNX AttributeProto.
///
/// ORT exposes OrtOpAttr via Node_GetAttributes / Node_GetAttributeByName, but the only way
/// to read a scalar/list payload is OrtApi::ReadOpAttr with an explicit OrtOpAttrType. This
/// helper first asks for the real type with OpAttr_GetType, then reads the value with the
/// matching type so no type guessing is required.
class AttrReader {
  public:
    AttrReader(const OrtApi & api, const OrtOpAttr & attr) : api_(api), attr_(attr) {}

    bool ToProto(ONNX_NAMESPACE::AttributeProto & proto, std::string & error) const {
        const char * name = nullptr;
        if (OrtStatus * status = api_.OpAttr_GetName(&attr_, &name); status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return false;
        }
        proto.set_name(name != nullptr ? name : "");

        OrtOpAttrType type = ORT_OP_ATTR_UNDEFINED;
        if (OrtStatus * status = api_.OpAttr_GetType(&attr_, &type); status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return false;
        }

        switch (type) {
            case ORT_OP_ATTR_FLOAT:
                {
                    float value = 0.0f;
                    if (!Read(&value, sizeof(value), ORT_OP_ATTR_FLOAT, error)) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::FLOAT);
                    proto.set_f(value);
                    return true;
                }
            case ORT_OP_ATTR_FLOATS:
                {
                    const auto values = ReadArray<float>(ORT_OP_ATTR_FLOATS, error);
                    if (!error.empty()) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::FLOATS);
                    for (float value : values) {
                        proto.add_floats(value);
                    }
                    return true;
                }
            case ORT_OP_ATTR_INT:
                {
                    int64_t value = 0;
                    if (!Read(&value, sizeof(value), ORT_OP_ATTR_INT, error)) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::INT);
                    proto.set_i(value);
                    return true;
                }
            case ORT_OP_ATTR_INTS:
                {
                    const auto values = ReadArray<int64_t>(ORT_OP_ATTR_INTS, error);
                    if (!error.empty()) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::INTS);
                    for (int64_t value : values) {
                        proto.add_ints(value);
                    }
                    return true;
                }
            case ORT_OP_ATTR_STRING:
                {
                    std::string value;
                    if (!ReadString(value, error)) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::STRING);
                    proto.set_s(std::move(value));
                    return true;
                }
            case ORT_OP_ATTR_STRINGS:
                {
                    std::string joined;
                    if (!ReadStrings(joined, error)) {
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::STRINGS);
                    // ORT writes the strings NUL-terminated and back-to-back.
                    size_t start = 0;
                    while (start < joined.size()) {
                        const size_t end  = joined.find('\0', start);
                        const size_t stop = end == std::string::npos ? joined.size() : end;
                        proto.add_strings(joined.substr(start, stop - start));
                        if (end == std::string::npos) {
                            break;
                        }
                        start = end + 1;
                    }
                    return true;
                }
            case ORT_OP_ATTR_TENSOR:
                {
                    OrtValue * tensor = nullptr;
                    if (OrtStatus * status = api_.OpAttr_GetTensorAttributeAsOrtValue(&attr_, &tensor);
                        status != nullptr) {
                        error = TakeErrorMessage(api_, status);
                        return false;
                    }
                    if (tensor == nullptr) {
                        error = "TENSOR attribute has no value";
                        return false;
                    }
                    proto.set_type(ONNX_NAMESPACE::AttributeProto::TENSOR);

                    try {
                        ReadTensorValue(api_, *tensor, *proto.mutable_t());
                    } catch (const std::exception & exception) {
                        error = exception.what();
                        api_.ReleaseValue(tensor);
                        return false;
                    }
                    api_.ReleaseValue(tensor);
                    return true;
                }
            case ORT_OP_ATTR_GRAPH:
            default:
                // GRAPH attributes (If/Loop/Scan bodies) are not consumed by the engine's
                // attribute readers. Skip them rather than failing the whole build.
                proto.set_type(ONNX_NAMESPACE::AttributeProto::UNDEFINED);
                return true;
        }
    }

  private:
    bool Read(void * data, size_t len, OrtOpAttrType type, std::string & error) const {
        size_t      written = 0;
        OrtStatus * status  = api_.ReadOpAttr(&attr_, type, data, len, &written);
        if (status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return false;
        }
        return true;
    }

    /// Reads an attribute whose payload size is unknown up front by probing with a
    /// first ReadOpAttr call using an oversized buffer. ORT reports the required byte count
    /// through `out` even when `len` is too small (it returns ORT_INVALID_ARGUMENT), so a
    /// two-pass read recovers the exact size.
    template <typename T> std::vector<T> ReadArray(OrtOpAttrType type, std::string & error) const {
        // First pass: ask with a zero-length buffer to learn the size.
        size_t      needed = 0;
        OrtStatus * status = api_.ReadOpAttr(&attr_, type, nullptr, 0, &needed);
        if (status != nullptr) {
            api_.ReleaseStatus(status);
        }
        if (needed == 0) {
            return {};
        }

        const size_t   count = (needed + sizeof(T) - 1) / sizeof(T);
        std::vector<T> values(count, T{});
        size_t         written = 0;
        status                 = api_.ReadOpAttr(&attr_, type, values.data(), needed, &written);
        if (status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return {};
        }
        values.resize(written / sizeof(T));
        return values;
    }

    bool ReadString(std::string & out, std::string & error) const {
        size_t      needed = 0;
        OrtStatus * status = api_.ReadOpAttr(&attr_, ORT_OP_ATTR_STRING, nullptr, 0, &needed);
        if (status != nullptr) {
            api_.ReleaseStatus(status);
        }
        if (needed == 0) {
            return true;
        }
        out.resize(needed);
        size_t written = 0;
        status         = api_.ReadOpAttr(&attr_, ORT_OP_ATTR_STRING, out.data(), needed, &written);
        if (status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return false;
        }
        out.resize(written);
        return true;
    }

    bool ReadStrings(std::string & out, std::string & error) const {
        size_t      needed = 0;
        OrtStatus * status = api_.ReadOpAttr(&attr_, ORT_OP_ATTR_STRINGS, nullptr, 0, &needed);
        if (status != nullptr) {
            api_.ReleaseStatus(status);
        }
        if (needed == 0) {
            return true;
        }
        out.resize(needed);
        size_t written = 0;
        status         = api_.ReadOpAttr(&attr_, ORT_OP_ATTR_STRINGS, out.data(), needed, &written);
        if (status != nullptr) {
            error = TakeErrorMessage(api_, status);
            return false;
        }
        out.resize(written);
        return true;
    }

    const OrtApi &    api_;
    const OrtOpAttr & attr_;
};

class ImportBuilder {
  public:
    ImportBuilder(const OrtApi & api, const OrtGraph & source, OrtImportMode mode) :
        api_(api),
        source_(source),
        mode_(mode) {
        result_.graph = std::make_unique<::spacemit::framework::SpineGraph>();
    }

    OrtGraphImportResult Build() {
        auto &       graph = *result_.graph;
        const char * name  = nullptr;
        Check(api_, api_.Graph_GetName(&source_, &name));
        graph.SetName(name ? name : "");
        Check(api_, api_.Graph_GetOnnxIRVersion(&source_, &graph.Source().ir_version));
        size_t count = 0;
        Check(api_, api_.Graph_GetNumOperatorSets(&source_, &count));
        std::vector<const char *> domains(count);
        std::vector<int64_t>      versions(count);
        if (count) {
            Check(api_, api_.Graph_GetOperatorSets(&source_, domains.data(), versions.data(), count));
        }
        for (size_t i = 0; i < count; ++i) {
            const std::string domain = domains[i] ? domains[i] : "";
            if (!graph.Source().operator_sets.emplace(domain, versions[i]).second) {
                SPINE_THROW_EX("Duplicate operator set domain: {}", domain);
            }
        }

        Check(api_, api_.Graph_GetNumInputs(&source_, &count));
        std::vector<const OrtValueInfo *> inputs(count);
        if (count) {
            Check(api_, api_.Graph_GetInputs(&source_, inputs.data(), count));
        }
        for (const auto * input : inputs) {
            auto * tensor = Value(input);
            if (!tensor) {
                SPINE_THROW_EX("Graph input has no value name");
            }
            graph.AddGraphInputs(tensor);
        }
        Check(api_, api_.Graph_GetNumOutputs(&source_, &count));
        std::vector<const OrtValueInfo *> outputs(count);
        if (count) {
            Check(api_, api_.Graph_GetOutputs(&source_, outputs.data(), count));
        }
        for (const auto * output : outputs) {
            auto * tensor = Value(output);
            if (!tensor) {
                SPINE_THROW_EX("Graph output has no value name");
            }
            graph.AddGraphOutputs(tensor);
        }
        Check(api_, api_.Graph_GetNumInitializers(&source_, &count));
        std::vector<const OrtValueInfo *> initializers(count);
        if (count) {
            Check(api_, api_.Graph_GetInitializers(&source_, initializers.data(), count));
        }
        for (const auto * initializer : initializers) {
            if (!Value(initializer)) {
                SPINE_THROW_EX("Initializer has no value name");
            }
        }
        Check(api_, api_.Graph_GetNumNodes(&source_, &count));
        result_.nodes_by_spine_index.resize(count);
        if (count) {
            Check(api_, api_.Graph_GetNodes(&source_, result_.nodes_by_spine_index.data(), count));
        }
        for (size_t i = 0; i < count; ++i) {
            const auto * source_node = result_.nodes_by_spine_index[i];
            if (!source_node) {
                SPINE_THROW_EX("Graph contains a null node");
            }
            Node(*source_node, i);
        }
        if (has_implicit_inputs_) {
            // Capture edges are not tensor ports in SpineGraph. Without those
            // dependencies, even fusing adjacent ordinary nodes may create a
            // cycle across control flow. Keep this scope on ORT until supported.
            for (size_t i = 0; i < count; ++i) {
                result_.unsupported_nodes[i] = "Graph contains implicit node inputs";
            }
        }
        graph.TopoSort();
        std::string error;
        if (!graph.Validate(&error)) {
            SPINE_THROW_EX("Invalid imported graph: {}", error);
        }
        return std::move(result_);
    }

  private:
    ::spacemit::framework::SpineTensor * Value(const OrtValueInfo * value) {
        if (!value) {
            return nullptr;
        }
        const char * raw_name = nullptr;
        Check(api_, api_.GetValueInfoName(value, &raw_name));
        if (!raw_name || raw_name[0] == '\0') {
            return nullptr;
        }
        const std::string name(raw_name);
        auto &            graph  = *result_.graph;
        auto              type   = ReadType(api_, *value);
        auto *            tensor = graph.GetSpineTensor(name);
        if (!tensor) {
            auto owned = std::make_unique<::spacemit::framework::SpineTensor>(name);
            tensor     = owned.get();
            graph.AddTensor(std::move(owned));
        } else if (const auto * previous = tensor->GetDeclaredType()) {
            type = MergeType(*previous, std::move(type), name);
        }
        tensor->SetDeclaredType(std::move(type));
        if (examined_values_.insert(name).second) {
            bool is_constant = false;
            Check(api_, api_.ValueInfo_IsConstantInitializer(value, &is_constant));
            if (mode_ == OrtImportMode::Capability) {
                if (!is_constant) {
                    return tensor;
                }
                // Querying the initializer maps external data. Most admission checks
                // need only the declaration, even when repeated on an induced graph.
                const auto * declared = tensor->GetDeclaredType();
                if (declared && declared->has_tensor_type() && declared->tensor_type().elem_type() &&
                    !tensor->IsDynamic()) {
                    graph.AddDeferredInitializer(*tensor, DeferredReader(api_, value, name, *declared));
                    return tensor;
                }
            }
            const OrtValue * initializer = nullptr;
            Check(api_, api_.ValueInfo_GetInitializerValue(value, &initializer));
            SPINE_EXPECT(initializer || !is_constant, "Missing initializer {}", name);
            if (initializer) {
                auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
                data->set_name(name);
                std::optional<std::string_view> borrowed;
                ReadTensorValue(api_, *initializer, *data,
                                mode_ == OrtImportMode::BorrowForCompile && is_constant ? &borrowed : nullptr);
                ONNX_NAMESPACE::TypeProto initializer_type;
                initializer_type.mutable_tensor_type()->set_elem_type(data->data_type());
                auto * shape = initializer_type.mutable_tensor_type()->mutable_shape();
                for (const auto dim : data->dims()) {
                    shape->add_dim()->set_dim_value(dim);
                }
                auto merged_type = MergeType(*tensor->GetDeclaredType(), std::move(initializer_type), name);
                if (is_constant) {
                    tensor->SetDeclaredType(std::move(merged_type));
                }
                if (borrowed) {
                    graph.AddBorrowedInitializer(std::move(data), *borrowed);
                } else {
                    graph.AddInitializerData(std::move(data), is_constant);
                }
            }
        }
        return tensor;
    }

    void Node(const OrtNode & source, size_t index) {
        auto         node  = std::make_unique<::spacemit::framework::SpineNode>();
        const char * value = nullptr;
        Check(api_, api_.Node_GetName(&source, &value));
        node->Name() = value && value[0] ? value : "node_" + std::to_string(index);
        Check(api_, api_.Node_GetOperatorType(&source, &value));
        node->OpType() = value ? value : "";
        Check(api_, api_.Node_GetDomain(&source, &value));
        node->OpDomain() = value ? value : "";
        int version      = 0;
        Check(api_, api_.Node_GetSinceVersion(&source, &version));
        node->SetSinceVersion(version);
        const auto & op = node->OpType();
        if (op == "QuantizeLinear" || op == "DynamicQuantizeLinear" || op == "DynamicQuantizeMatMul") {
            result_.graph->Source().has_activation_quant = true;
        }

        size_t count = 0;
        Check(api_, api_.Node_GetNumImplicitInputs(&source, &count));
        has_implicit_inputs_ |= count != 0;
        Check(api_, api_.Node_GetNumInputs(&source, &count));
        std::vector<const OrtValueInfo *> inputs(count);
        if (count) {
            Check(api_, api_.Node_GetInputs(&source, inputs.data(), count));
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            auto * tensor = Value(inputs[i]);
            node->Inputs().push_back(tensor);
            if (tensor) {
                tensor->AddConsumer(::spacemit::framework::SpineNodeArg(node.get(), i, false));
            }
        }
        Check(api_, api_.Node_GetNumOutputs(&source, &count));
        std::vector<const OrtValueInfo *> outputs(count);
        if (count) {
            Check(api_, api_.Node_GetOutputs(&source, outputs.data(), count));
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            auto * tensor = Value(outputs[i]);
            node->Outputs().push_back(tensor);
            if (tensor) {
                if (tensor->GetProducer().Exists()) {
                    SPINE_THROW_EX("Multiple producers for {}", tensor->Name());
                }
                tensor->SetProducer(::spacemit::framework::SpineNodeArg(node.get(), i, true));
            }
        }
        for (const auto * ports : { &node->Inputs(), &node->Outputs() }) {
            for (const auto * tensor : *ports) {
                if (tensor && (!tensor->GetDeclaredType() || !tensor->GetDeclaredType()->has_tensor_type())) {
                    result_.unsupported_nodes[index] = "Non-tensor or missing type for " + tensor->Name();
                }
            }
        }
        Check(api_, api_.Node_GetNumAttributes(&source, &count));
        std::vector<const OrtOpAttr *> attributes(count);
        if (count) {
            Check(api_, api_.Node_GetAttributes(&source, attributes.data(), count));
        }
        for (const auto * attribute : attributes) {
            if (!attribute) {
                SPINE_THROW_EX("Node has a null attribute");
            }
            ONNX_NAMESPACE::AttributeProto proto;
            std::string                    error;
            if (!AttrReader(api_, *attribute).ToProto(proto, error)) {
                SPINE_THROW_EX("Attribute decode failed for {}: {}", node->Name(), error);
            }
            if (proto.type() == ONNX_NAMESPACE::AttributeProto::UNDEFINED) {
                result_.unsupported_nodes[index] = "Unsupported attribute " + proto.name();
            } else {
                node->Attributes().emplace(proto.name(), std::move(proto));
            }
        }
        result_.graph->AddNode(std::move(node));
    }

    const OrtApi &                  api_;
    const OrtGraph &                source_;
    OrtImportMode                   mode_;
    OrtGraphImportResult            result_;
    std::unordered_set<std::string> examined_values_;
    bool                            has_implicit_inputs_{ false };
};

}  // namespace

OrtStatus * OrtGraphImporter::Import(const OrtApi &         api,
                                     const OrtGraph &       source,
                                     OrtGraphImportResult & result,
                                     OrtImportMode          mode) {
    try {
        auto imported = ImportBuilder(api, source, mode).Build();
        result        = std::move(imported);
        return nullptr;
    } catch (const std::exception & error) {
        return api.CreateStatus(ORT_FAIL, error.what());
    }
}

OrtStatus * OrtGraphImporter::ReadBindings(const OrtApi &                            api,
                                           const OrtNode &                           fused_node,
                                           const ::spacemit::framework::SpineGraph & graph,
                                           OrtGraphBindings &                        result) {
    try {
        OrtGraphBindings bindings;
        for (const bool input : { true, false }) {
            size_t count = 0;
            Check(api,
                  input ? api.Node_GetNumInputs(&fused_node, &count) : api.Node_GetNumOutputs(&fused_node, &count));
            std::vector<const OrtValueInfo *> values(count);
            if (count) {
                Check(api, input ? api.Node_GetInputs(&fused_node, values.data(), count) :
                                   api.Node_GetOutputs(&fused_node, values.data(), count));
            }
            auto & names = input ? bindings.inputs : bindings.outputs;
            for (const auto * value : values) {
                const char * name = nullptr;
                if (value) {
                    Check(api, api.GetValueInfoName(value, &name));
                }
                names.emplace_back(name ? name : "");
                if (!names.back().empty() && !graph.GetSpineTensor(names.back())) {
                    SPINE_THROW_EX("Fused node boundary is absent from imported graph: {}", names.back());
                }
            }
        }
        result = std::move(bindings);
        return nullptr;
    } catch (const std::exception & error) {
        return api.CreateStatus(ORT_FAIL, error.what());
    }
}

}  // namespace onnxruntime::spacemit::frontend
