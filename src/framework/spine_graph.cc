// Copyright (c) 2023 SpacemiT. All rights reserved.
// Copyright(C) 2021 Intel Corporation
// Licensed under the MIT License

#include "framework/spine_graph.h"

#include "utils/node_helper.h"
#include "utils/utils.h"

namespace spacemit::framework {

using ::spacemit::core::SpineDims;

int64_t SpineTensorInfo::ElementCount() const {
    if (dtype == core::dtype::kUndefined && shape.empty()) {
        return 0;
    }
    if (std::any_of(shape.begin(), shape.end(), [](int64_t extent) { return extent < 0; })) {
        return core::kSpineDynamicDim;
    }
    const auto count = core::TensorElementCount(shape.size(), shape.data());
    SPINE_EXPECT(count <= INT64_MAX, "tensor element count overflows");
    return static_cast<int64_t>(count);
}

int64_t SpineTensorInfo::GetMemSize() const {
    const auto width = core::DTypeBytes(dtype);
    const auto count = ElementCount();
    SPINE_EXPECT(count >= 0, "tensor shape is unresolved");
    SPINE_EXPECT(count <= INT64_MAX / width, "tensor byte size overflows");
    return count * width;
}

void SpineGraphIOTensor::Reset(SpineTensorInfo info, void * data) {
    SPINE_EXPECT(info.element_strides.empty(), "graph I/O requires compact metadata");
    const auto bytes = static_cast<size_t>(info.GetMemSize());
    const auto view  = core::MakeTensor(data, info.dtype, info.shape.size(), info.shape.data());
    // Moving the shape vector preserves the addresses borrowed by view.
    info_            = std::move(info);
    view_            = view;
    capacity_        = data ? bytes : 0;
    present_         = true;
}

void SpineGraphIOTensor::Clear() {
    info_.Clear();
    view_     = {};
    capacity_ = 0;
    present_  = false;
}

void SpineGraphIOTensor::SetBufferRaw(void * data, size_t capacity) {
    SPINE_EXPECT(capacity >= static_cast<size_t>(info_.GetMemSize()), "tensor storage is undersized");
    view_.data = data;
    capacity_  = capacity;
}

namespace {

template <typename T, typename Field> std::string DecodeTyped(const Field & field, size_t count) {
    SPINE_EXPECT(static_cast<size_t>(field.size()) == count && count <= SIZE_MAX / sizeof(T),
                 "initializer typed payload size mismatch");
    std::string bytes(count * sizeof(T), '\0');
    for (size_t i = 0; i < count; ++i) {
        const T value = static_cast<T>(field.Get(static_cast<int>(i)));
        std::memcpy(bytes.data() + i * sizeof(T), &value, sizeof(T));
    }
    return bytes;
}

std::shared_ptr<const ONNX_NAMESPACE::TensorProto> NormalizeInitializerData(
    std::shared_ptr<const ONNX_NAMESPACE::TensorProto> data) {
    // Keep already-raw payloads shared, including types used only by capability
    // checks. Backend support is checked when interpreting the tensor metadata.
    if (data->has_raw_data()) {
        return data;
    }
    const auto  n = core::TensorElementCount(static_cast<size_t>(data->dims_size()), data->dims().data());
    std::string bytes;
    switch (data->data_type()) {
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
            bytes = DecodeTyped<float>(data->float_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE:
            bytes = DecodeTyped<double>(data->double_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_INT64:
            bytes = DecodeTyped<int64_t>(data->int64_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
            bytes = DecodeTyped<uint64_t>(data->uint64_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
            bytes = DecodeTyped<uint32_t>(data->uint64_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
        case ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16:
        case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
            bytes = DecodeTyped<uint16_t>(data->int32_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_INT16:
            bytes = DecodeTyped<int16_t>(data->int32_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_INT32:
            bytes = DecodeTyped<int32_t>(data->int32_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_INT8:
            bytes = DecodeTyped<int8_t>(data->int32_data(), n);
            break;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
        case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
            bytes = DecodeTyped<uint8_t>(data->int32_data(), n);
            break;
        default:
            return data;
    }
    ONNX_NAMESPACE::TensorProto metadata(*data);
    metadata.clear_float_data();
    metadata.clear_double_data();
    metadata.clear_int32_data();
    metadata.clear_int64_data();
    metadata.clear_uint64_data();
    // Copy only metadata so cleared typed-field capacity is not retained next
    // to the normalized payload for the graph's lifetime.
    auto normalized = std::make_shared<ONNX_NAMESPACE::TensorProto>(metadata);
    normalized->set_raw_data(std::move(bytes));
    return normalized;
}

// Unsupported declarations can belong to nodes that stay on ORT. Decode
// without throwing while building the source graph, before partitioning.
DLDataType DeclaredDType(int data_type) {
    switch (data_type) {
        case ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED:
            return core::dtype::kUndefined;
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT16:
            return core::dtype::kFloat16;
        case ONNX_NAMESPACE::TensorProto_DataType_FLOAT:
            return core::dtype::kFloat32;
        case ONNX_NAMESPACE::TensorProto_DataType_DOUBLE:
            return core::dtype::kFloat64;
        case ONNX_NAMESPACE::TensorProto_DataType_INT64:
            return core::dtype::kInt64;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT64:
            return core::dtype::kUInt64;
        case ONNX_NAMESPACE::TensorProto_DataType_INT32:
            return core::dtype::kInt32;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT32:
            return core::dtype::kUInt32;
        case ONNX_NAMESPACE::TensorProto_DataType_INT16:
            return core::dtype::kInt16;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT16:
            return core::dtype::kUInt16;
        case ONNX_NAMESPACE::TensorProto_DataType_INT8:
            return core::dtype::kInt8;
        case ONNX_NAMESPACE::TensorProto_DataType_UINT8:
            return core::dtype::kUInt8;
        case ONNX_NAMESPACE::TensorProto_DataType_BOOL:
            return core::dtype::kBool;
        default:
            return core::dtype::kUndefined;
    }
}

}  // namespace

int SpineTensor::ConvertToOnnxDataType(DLDataType data_type) {
    switch (core::DTypeKey(data_type)) {
        case core::DTypeKey(core::dtype::kFloat16):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case core::DTypeKey(core::dtype::kFloat32):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case core::DTypeKey(core::dtype::kFloat64):
            return ONNX_NAMESPACE::TensorProto_DataType_DOUBLE;
        case core::DTypeKey(core::dtype::kInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        case core::DTypeKey(core::dtype::kUInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT64;
        case core::DTypeKey(core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case core::DTypeKey(core::dtype::kUInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT32;
        case core::DTypeKey(core::dtype::kInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_INT16;
        case core::DTypeKey(core::dtype::kUInt16):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT16;
        case core::DTypeKey(core::dtype::kInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_INT8;
        case core::DTypeKey(core::dtype::kUInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_UINT8;
        case core::DTypeKey(core::dtype::kBool):
            return ONNX_NAMESPACE::TensorProto_DataType_BOOL;
        default:
            return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
}

namespace {
void FillTypeFromTensor(const SpineTensor & tensor, ONNX_NAMESPACE::TypeProto * type_proto) {
    auto * tensor_type = type_proto->mutable_tensor_type();
    auto   data_type   = core::dtype::kUndefined;
    try {
        data_type = tensor.Type();
    } catch (...) {
        data_type = core::dtype::kUndefined;
    }
    tensor_type->set_elem_type(SpineTensor::ConvertToOnnxDataType(data_type));

    if (!tensor.HasKnownRank()) {
        tensor_type->clear_shape();
        return;
    }
    auto * shape_proto = tensor_type->mutable_shape();
    shape_proto->clear_dim();
    const auto * declared_shape = tensor.GetShape();
    const auto   dims           = tensor.Dim();
    for (size_t i = 0; i < dims.size(); ++i) {
        auto * dim_proto = shape_proto->add_dim();
        auto   dim_value = dims[i];
        if (dim_value < 0) {
            if (declared_shape != nullptr && static_cast<int>(i) < declared_shape->dim_size() &&
                declared_shape->dim(static_cast<int>(i)).has_dim_param() &&
                !declared_shape->dim(static_cast<int>(i)).dim_param().empty()) {
                dim_proto->set_dim_param(declared_shape->dim(static_cast<int>(i)).dim_param());
            }
        } else {
            dim_proto->set_dim_value(dim_value);
        }
    }
}

void FillValueInfoFromTensor(const SpineTensor * tensor, ONNX_NAMESPACE::ValueInfoProto * value_info) {
    if (tensor == nullptr || value_info == nullptr) {
        return;
    }
    value_info->set_name(tensor->Name());
    FillTypeFromTensor(*tensor, value_info->mutable_type());
}

}  // namespace

SpineTensor SpineNode::empty_tensor_ = SpineTensor("");

void SpineTensor::SetDeclaredType(ONNX_NAMESPACE::TypeProto type) {
    declared_dtype_ = DeclaredDType(type.tensor_type().elem_type());
    arg_type_proto_ = std::make_unique<ONNX_NAMESPACE::TypeProto>(std::move(type));
}

SpineTensor::SpineTensor(std::string name) : tensor_name_(std::move(name)) {}

const std::string & SpineTensor::Name() const {
    return tensor_name_;
}

void SpineTensor::CopyDeclaredTypeFrom(const SpineTensor & source) {
    declared_dtype_ = source.declared_dtype_;
    arg_type_proto_ =
        source.arg_type_proto_ ? std::make_unique<ONNX_NAMESPACE::TypeProto>(*source.arg_type_proto_) : nullptr;
}

const ONNX_NAMESPACE::TensorShapeProto * SpineTensor::GetShape() const {
    if (!arg_type_proto_ || !arg_type_proto_->has_tensor_type()) {
        return nullptr;
    }

    const auto & tensor_type = arg_type_proto_->tensor_type();
    return tensor_type.has_shape() ? &tensor_type.shape() : nullptr;
}

const SpineDims * SpineTensor::ShapeOverride() const {
    if (runtime_info_.dtype != core::dtype::kUndefined) {
        return &runtime_info_.shape;
    }
    return explicit_shape_ ? &*explicit_shape_ : nullptr;
}

bool SpineTensor::HasKnownRank() const {
    return ShapeOverride() || GetShape();
}

size_t SpineTensor::Rank() const {
    if (const auto * dims = ShapeOverride()) {
        return dims->size();
    }
    const auto * declared = GetShape();
    return declared ? declared->dim_size() : 0;
}

int64_t SpineTensor::DimAt(size_t axis) const {
    if (const auto * dims = ShapeOverride()) {
        SPINE_EXPECT(axis < dims->size(), "Invalid axis {} for {}", axis, Name());
        return (*dims)[axis];
    }
    const auto * declared = GetShape();
    SPINE_EXPECT(declared && axis < static_cast<size_t>(declared->dim_size()), "Invalid axis {} for {}", axis, Name());
    const auto & dim = declared->dim(static_cast<int>(axis));
    return dim.has_dim_value() ? dim.dim_value() : core::kSpineDynamicDim;
}

SpineDims SpineTensor::Dim() const {
    if (const auto * dims = ShapeOverride()) {
        return *dims;
    }
    SpineDims shape;
    if (const auto * declared = GetShape()) {
        shape.reserve(declared->dim_size());
        for (const auto & dim : declared->dim()) {
            shape.push_back(dim.has_dim_value() ? dim.dim_value() : core::kSpineDynamicDim);
        }
    }
    return shape;
}

DLDataType SpineTensor::ConvertToDType(int data_type) {
    const auto type = DeclaredDType(data_type);
    SPINE_EXPECT(type != core::dtype::kUndefined || data_type == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED,
                 "Unsupported data type: {}", data_type);
    return type;
}

DLDataType SpineTensor::Type() const {
    if (runtime_info_.dtype != core::dtype::kUndefined) {
        return runtime_info_.dtype;
    }
    // Older builders supplied a byte carrier alongside the ONNX BOOL declaration.
    if (explicit_dtype_ != core::dtype::kUndefined &&
        !(explicit_dtype_ == core::dtype::kUInt8 && declared_dtype_ == core::dtype::kBool)) {
        return explicit_dtype_;
    }
    SPINE_EXPECT(arg_type_proto_, "Missing tensor type for {}", Name());
    SPINE_EXPECT(declared_dtype_ != core::dtype::kUndefined ||
                     arg_type_proto_->tensor_type().elem_type() == ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED,
                 "Unsupported data type: {}", arg_type_proto_->tensor_type().elem_type());
    return declared_dtype_;
}

bool SpineTensor::IsDynamic() const {
    if (!HasKnownRank()) {
        return true;
    }
    const auto dims = Dim();
    return std::any_of(dims.begin(), dims.end(), [](int64_t dim) { return dim < 0; });
}

bool SpineTensor::IsConstant() const {
    return isConstant_;
}

bool SpineTensor::Exists() const {
    return !(tensor_name_ == "");
}

void SpineTensor::SetProducer(const SpineNodeArg & arg) {
    producer_ = arg;
}

void SpineTensor::ResetProducer() {
    producer_ = SpineNodeArg();
}

void SpineTensor::AddConsumer(const SpineNodeArg & arg) {
    consumers_.push_back(arg);
}

void SpineTensor::RemoveConsumer(const SpineNodeArg & arg) {
    consumers_.erase(std::remove(consumers_.begin(), consumers_.end(), arg), consumers_.end());
}

std::string & SpineNode::Name() {
    return name_;
}

const std::string & SpineNode::Name() const {
    return name_;
}

std::string & SpineNode::OpType() {
    return op_type_;
}

const std::string & SpineNode::OpType() const {
    return op_type_;
}

const std::string & SpineNode::OpDomain() const {
    return op_domain_;
}

std::string & SpineNode::OpDomain() {
    return op_domain_;
}

std::vector<SpineTensor *> & SpineNode::Inputs() {
    return inputs_;
}

std::vector<SpineTensor *> & SpineNode::Outputs() {
    return outputs_;
}

std::vector<const SpineNode *> SpineNode::GetInputNodes() const {
    std::vector<const SpineNode *> nodes;
    for (const auto * input : inputs_) {
        if (input && input->GetProducer().Exists()) {
            nodes.push_back(input->GetProducer().GetNode());
        }
    }
    std::sort(nodes.begin(), nodes.end(), [](const auto * a, const auto * b) { return a->Index() < b->Index(); });
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

std::vector<const SpineNode *> SpineNode::GetOutputNodes() const {
    std::vector<const SpineNode *> nodes;
    for (auto * output : outputs_) {
        if (output) {
            for (const auto & consumer : output->GetConsumers()) {
                if (consumer.Exists()) {
                    nodes.push_back(consumer.GetNode());
                }
            }
        }
    }
    std::sort(nodes.begin(), nodes.end(), [](const auto * a, const auto * b) { return a->Index() < b->Index(); });
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

size_t & SpineNode::Index() {
    return index_;
}

SpineTensor & SpineNode::Input(int index) {
    if (inputs_.size() <= (size_t) index) {
        return empty_tensor_;
    }
    if (inputs_[index] && inputs_[index]->Exists()) {
        return *inputs_[index];
    }
    return empty_tensor_;
}

const SpineTensor & SpineNode::Input(int index) const {
    if (inputs_.size() <= (size_t) index) {
        return empty_tensor_;
    }
    if (inputs_[index] && inputs_[index]->Exists()) {
        return *inputs_[index];
    }
    return empty_tensor_;
}

SpineTensor * SpineNode::InputPtr(int index) {
    if (inputs_.size() <= (size_t) index) {
        return &empty_tensor_;
    }
    if (inputs_[index] && inputs_[index]->Exists()) {
        return inputs_[index];
    }
    return &empty_tensor_;
}

const SpineTensor * SpineNode::InputPtr(int index) const {
    if (inputs_.size() <= (size_t) index) {
        return &empty_tensor_;
    }
    if (inputs_[index] && inputs_[index]->Exists()) {
        return inputs_[index];
    }
    return &empty_tensor_;
}

size_t SpineNode::InputCount() {
    return inputs_.size();
}

size_t SpineNode::InputCount() const {
    return inputs_.size();
}

SpineTensor & SpineNode::Output(int index) {
    return *outputs_[index];
}

const SpineTensor & SpineNode::Output(int index) const {
    return *outputs_[index];
}

SpineTensor * SpineNode::OutputPtr(int index) {
    return outputs_[index];
}

const SpineTensor * SpineNode::OutputPtr(int index) const {
    return outputs_[index];
}

size_t SpineNode::OutputCount() {
    return outputs_.size();
}

size_t SpineNode::OutputCount() const {
    return outputs_.size();
}

NodeAttributes & SpineNode::Attributes() {
    return *attr_;
}

const NodeAttributes & SpineNode::Attributes() const {
    return *attr_;
}

int SpineNode::SinceVersion() const {
    return since_version_;
}

void SpineNode::AppendPostOpIndex(size_t index) {
    postops_index_.push_back(index);
}

const std::vector<std::size_t> & SpineNode::GetPostOpsIndex() {
    return postops_index_;
}

void SpineNode::AddAttribute(const std::string & name, const std::string & value) {
    attr_->insert({ name, ::spacemit::utils::NodeAttrHelper::make_attribute(name, value) });
}

void SpineNode::AddAttribute(const std::string & name, const float value) {
    attr_->insert({ name, ::spacemit::utils::NodeAttrHelper::make_attribute(name, value) });
}

void SpineNode::AddAttribute(const std::string & name, const int value) {
    attr_->insert({ name, ::spacemit::utils::NodeAttrHelper::make_attribute(name, value) });
}

void SpineNode::AddAttribute(const std::string & name, const std::vector<int> & value) {
    attr_->insert({ name, ::spacemit::utils::NodeAttrHelper::make_attribute(name, value) });
}

void SpineNode::AddAttribute(const std::string & name, const SpineDims & value) {
    std::vector<int> int_value;
    int_value.reserve(value.size());
    for (auto dim : value) {
        int_value.push_back(static_cast<int>(dim));
    }
    this->AddAttribute(name, int_value);
}

void SpineNode::AddAttribute(const std::string & name, const std::vector<float> & value) {
    attr_->insert({ name, ::spacemit::utils::NodeAttrHelper::make_attribute(name, value) });
}

void SpineNode::ToProto(ONNX_NAMESPACE::NodeProto & node_proto) {
    node_proto.set_name(Name());
    node_proto.set_op_type(OpType());
    node_proto.set_domain(OpDomain());

    for (auto * input : Inputs()) {
        if (input) {
            node_proto.add_input(input->Name());
        } else {
            node_proto.add_input("");
        }
    }
    for (auto * output : Outputs()) {
        node_proto.add_output(output ? output->Name() : "");
    }

    for (auto & attr : Attributes()) {
        auto * attr_proto = node_proto.mutable_attribute()->Add();
        *attr_proto       = attr.second;
    }
}

SpineGraph::SpineGraph(const SpineGraph & other) :
    nodes_in_topological_order_(other.nodes_in_topological_order_),
    graph_name_(other.graph_name_),
    is_dynamic_(other.is_dynamic_),
    dump_model_proto_(other.dump_model_proto_),
    has_dump_model_proto_(other.has_dump_model_proto_),
    source_(other.source_),
    initializer_data_(other.initializer_data_) {
    std::unordered_map<const SpineTensor *, SpineTensor *> tensor_map;
    tensor_map.reserve(other.graph_tensors_.size());
    for (const auto & [tensor_name, tensor] : other.graph_tensors_) {
        if (!tensor) {
            continue;
        }

        auto cloned_tensor             = std::make_unique<SpineTensor>();
        cloned_tensor->explicit_shape_ = tensor->explicit_shape_;
        cloned_tensor->explicit_dtype_ = tensor->explicit_dtype_;
        cloned_tensor->runtime_info_   = tensor->runtime_info_;
        cloned_tensor->tensor_name_    = tensor->tensor_name_;
        cloned_tensor->CopyDeclaredTypeFrom(*tensor);
        cloned_tensor->isConstant_    = tensor->isConstant_;
        cloned_tensor->isGraphOutput_ = tensor->isGraphOutput_;
        cloned_tensor->isInitializer_ = tensor->isInitializer_;

        tensor_map.emplace(tensor.get(), cloned_tensor.get());
        graph_tensors_.emplace(tensor_name, std::move(cloned_tensor));
    }

    std::unordered_map<const SpineNode *, SpineNode *> node_map;
    node_map.reserve(other.graph_nodes_.size());
    graph_nodes_.resize(other.graph_nodes_.size());
    for (size_t i = 0; i < other.graph_nodes_.size(); ++i) {
        const auto & node = other.graph_nodes_[i];
        if (!node) {
            continue;
        }

        auto cloned_node                      = std::make_unique<SpineNode>();
        cloned_node->since_version_           = node->since_version_;
        cloned_node->name_                    = node->name_;
        cloned_node->op_type_                 = node->op_type_;
        cloned_node->op_domain_               = node->op_domain_;
        cloned_node->index_                   = node->index_;
        cloned_node->attr_                    = std::make_unique<NodeAttributes>(*node->attr_);
        cloned_node->postops_index_           = node->postops_index_;
        cloned_node->fold_constant_candidate_ = node->fold_constant_candidate_;

        node_map.emplace(node.get(), cloned_node.get());
        graph_nodes_[i] = std::move(cloned_node);
    }

    for (size_t i = 0; i < other.graph_nodes_.size(); ++i) {
        const auto & node = other.graph_nodes_[i];
        if (!node) {
            continue;
        }

        auto * cloned_node = graph_nodes_[i].get();
        cloned_node->inputs_.reserve(node->inputs_.size());
        for (auto * input_tensor : node->inputs_) {
            cloned_node->inputs_.push_back(input_tensor ? tensor_map.at(input_tensor) : nullptr);
        }

        cloned_node->outputs_.reserve(node->outputs_.size());
        for (auto * output_tensor : node->outputs_) {
            cloned_node->outputs_.push_back(output_tensor ? tensor_map.at(output_tensor) : nullptr);
        }
    }

    for (const auto & [tensor_name, tensor] : other.graph_tensors_) {
        if (!tensor) {
            continue;
        }

        auto * cloned_tensor = graph_tensors_.at(tensor_name).get();
        auto   producer      = tensor->producer_;
        if (producer.Exists()) {
            cloned_tensor->producer_ =
                SpineNodeArg(node_map.at(producer.GetNode()), producer.GetIndex(), producer.IsOutput());
        }

        cloned_tensor->consumers_.reserve(tensor->consumers_.size());
        for (const auto & consumer_ref : tensor->consumers_) {
            auto consumer = consumer_ref;
            if (consumer.Exists()) {
                cloned_tensor->consumers_.emplace_back(node_map.at(consumer.GetNode()), consumer.GetIndex(),
                                                       consumer.IsOutput());
            } else {
                cloned_tensor->consumers_.emplace_back();
            }
        }
    }

    inputs_.reserve(other.inputs_.size());
    for (auto * tensor : other.inputs_) {
        inputs_.push_back(tensor ? tensor_map.at(tensor) : nullptr);
    }

    outputs_.reserve(other.outputs_.size());
    for (auto * tensor : other.outputs_) {
        outputs_.push_back(tensor ? tensor_map.at(tensor) : nullptr);
    }

    initializers_.reserve(other.initializers_.size());
    for (auto * tensor : other.initializers_) {
        initializers_.push_back(tensor ? tensor_map.at(tensor) : nullptr);
    }
}

SpineGraph::SpineGraph() {}

bool SpineGraph::IsDynamic() {
    return is_dynamic_;
}

void SpineGraph::TopoSort() {
    nodes_in_topological_order_.clear();

    std::unordered_map<size_t, int> indegrees;
    for (auto & node : graph_nodes_) {
        if (node.get()) {
            indegrees[node->Index()] = 0;
        }
    }

    for (auto & e : graph_tensors_) {
        auto tensor = e.second.get();
        if (tensor->Exists() && tensor->GetProducer().GetNode()) {
            for (auto edge : tensor->GetConsumers()) {
                if (edge.GetNode()) {
                    indegrees[edge.GetNode()->Index()]++;
                }
            }
        }
    }

#if 0
  std::queue<SpineNode*> queue;
  for (auto e : indegrees) {
    if (e.second == 0) {
      queue.push(graph_nodes_[e.first].get());
    }
  }
  // BFS
  while (!queue.empty()) {
    auto cur = queue.front();
    queue.pop();
    nodes_in_topological_order_.push_back(cur->Index());
    for (auto output : cur->Outputs()) {
      if (output && output->Exists()) {
        for (auto edge : output->GetConsumers()) {
          indegrees[edge.GetNode()->Index()] -= 1;
          if (indegrees[edge.GetNode()->Index()] == 0) {
            queue.push(edge.GetNode());
          }
        }
      }
    }
  }
#else
    // DFS
    std::deque<SpineNode *> queue;
    for (auto e : indegrees) {
        if (e.second == 0) {
            queue.push_back(graph_nodes_[e.first].get());
        }
    }

    while (!queue.empty()) {
        auto cur = queue.front();
        queue.pop_front();
        nodes_in_topological_order_.push_back(cur->Index());
        std::deque<SpineNode *> children;
        for (auto output : cur->Outputs()) {
            if (output && output->Exists()) {
                for (auto edge : output->GetConsumers()) {
                    indegrees[edge.GetNode()->Index()] -= 1;
                    if (indegrees[edge.GetNode()->Index()] == 0) {
                        children.push_back(edge.GetNode());
                    }
                }
            }
        }

        while (!children.empty()) {
            auto child = children.front();
            children.pop_front();
            queue.push_front(child);
        }
    }
#endif

    assert(indegrees.size() == nodes_in_topological_order_.size());
}

std::vector<size_t> SpineGraph::GetSpineNodesInTopologicalOrder() const {
    const_cast<SpineGraph *>(this)->TopoSort();
    return nodes_in_topological_order_;
}

SpineNode * SpineGraph::GetSpineNode(size_t node_index) const {
    return graph_nodes_[node_index].get();
}

SpineTensor * SpineGraph::GetSpineTensor(const std::string & tensor_name) const {
    const auto it = graph_tensors_.find(tensor_name);
    return it == graph_tensors_.end() ? nullptr : it->second.get();
}

size_t SpineGraph::GetMaxNodeIndex() const {
    return graph_nodes_.size();
}

std::vector<SpineNode *> SpineGraph::GetSpineNodes() const {
    std::vector<SpineNode *> result;
    for (auto & node : graph_nodes_) {
        if (node.get()) {
            result.push_back(node.get());
        }
    }
    return result;
}

std::vector<SpineTensor *> SpineGraph::GetGraphInputs() const {
    return inputs_;
}

std::vector<SpineTensor *> SpineGraph::GetGraphOutputs() const {
    return outputs_;
}

std::vector<SpineTensor *> SpineGraph::GetGraphInitializers() const {
    return initializers_;
}

bool SpineGraph::IsInitializer(const std::string & name) const {
    const auto * tensor = GetSpineTensor(name);
    return tensor && tensor->isInitializer_;
}

bool SpineGraph::HasInitializer(const std::string & name) const {
    return IsInitializer(name) || initializer_data_.count(name) != 0;
}

SpineTensorInfo SpineGraph::Initializer::GetTensorInfo() const {
    SPINE_EXPECT(data, "initializer has no payload");
    return SpineTensorInfo(SpineTensor::ConvertToDType(data->data_type()),
                           SpineDims(data->dims().begin(), data->dims().end()));
}

std::string_view SpineGraph::Initializer::RawData() const {
    SPINE_EXPECT(data && (borrowed || data->has_raw_data()), "initializer has no raw payload");
    const auto bytes = borrowed.value_or(data->raw_data());
    SPINE_EXPECT(static_cast<size_t>(GetTensorInfo().GetMemSize()) == bytes.size(), "initializer {} raw size mismatch",
                 data->name());
    return bytes;
}

ConstantBuffer SpineGraph::Initializer::Buffer() const {
    const auto   raw = RawData();
    const auto * ptr = reinterpret_cast<const uint8_t *>(raw.data());
    if (borrowed) {
        return ByteView(ptr, raw.size());
    }
    return OwnedSlice(std::shared_ptr<const uint8_t>(data, ptr), raw.size(), 0, raw.size());
}

const SpineGraph::Initializer * SpineGraph::GetInitializer(const std::string & name) const {
    const auto it = initializer_data_.find(name);
    return it == initializer_data_.end() ? nullptr : &it->second;
}

void SpineGraph::AddInitializerData(std::shared_ptr<const ONNX_NAMESPACE::TensorProto> data, bool is_constant) {
    SPINE_EXPECT(data != nullptr, "Initializer data is missing");
    auto * tensor = GetSpineTensor(data->name());
    SPINE_EXPECT(tensor != nullptr, "Initializer tensor is missing: {}", data->name());
    const auto name = data->name();
    SPINE_EXPECT(initializer_data_.count(name) == 0, "Duplicate initializer: {}", name);
    initializer_data_.emplace(name, Initializer{ NormalizeInitializerData(std::move(data)), is_constant });
    if (is_constant) {
        AddGraphInitializers(tensor);
    }
}

void SpineGraph::AddBorrowedInitializer(std::shared_ptr<ONNX_NAMESPACE::TensorProto> metadata, std::string_view bytes) {
    const auto & name   = metadata->name();
    auto *       tensor = GetSpineTensor(name);
    SPINE_EXPECT(tensor && !metadata->has_raw_data(), "Invalid initializer view: {}", name);
    // Some shape and encoding readers still require a TensorProto. Materialize
    // only a requested parameter, never the matrix just to register it in PIR.
    Initializer entry{ metadata, true,
                       [metadata, bytes]() {
                           if (!metadata->has_raw_data()) {
                               metadata->set_raw_data(bytes.data(), bytes.size());
                           }
                           return metadata.get();
                       },
                       bytes };
    SPINE_EXPECT(initializer_data_.emplace(name, std::move(entry)).second, "Duplicate initializer: {}", name);
    AddGraphInitializers(tensor);
}

void SpineGraph::AddDeferredInitializer(SpineTensor & tensor, InitializerReader read) {
    SPINE_EXPECT(read && GetSpineTensor(tensor.Name()) == &tensor &&
                     initializer_data_.emplace(tensor.Name(), Initializer{ nullptr, true, std::move(read) }).second,
                 "Invalid initializer declaration: {}", tensor.Name());
    AddGraphInitializers(&tensor);
}

const ONNX_NAMESPACE::TensorProto * SpineGraph::GetConstantInitializer(const std::string & name) const {
    const auto * init = GetInitializer(name);
    if (!init || !init->is_constant) {
        return nullptr;
    }
    return init->read ? init->read() : init->data.get();
}

bool SpineGraph::GetInitializedTensor(const std::string & name, const ONNX_NAMESPACE::TensorProto *& value) const {
    const auto * init = GetInitializer(name);
    value             = init && !init->is_constant ? init->data.get() : GetConstantInitializer(name);
    return value != nullptr;
}

void SpineGraph::CopyInitializerFrom(const SpineGraph & source, const std::string & name) {
    auto * tensor = GetSpineTensor(name);
    SPINE_EXPECT(tensor != nullptr, "Initializer tensor is missing: {}", name);
    if (const auto it = source.initializer_data_.find(name); it != source.initializer_data_.end()) {
        initializer_data_.emplace(name, it->second);
    }
    if (source.IsConstantInitializer(name)) {
        AddGraphInitializers(tensor);
    }
}

void SpineGraph::ReleaseCompileTimeInitializerData() {
    for (auto & [name, initializer] : initializer_data_) {
        // An overridable input still needs its default on later calls.
        if (initializer.is_constant) {
            initializer.data.reset();
            initializer.read = {};
            initializer.borrowed.reset();
        }
    }
}

void SpineGraph::AddGraphInputs(SpineTensor * tensor) {
    inputs_.push_back(tensor);
    is_dynamic_ = is_dynamic_ || tensor->IsDynamic();
}

void SpineGraph::AddGraphOutputs(SpineTensor * tensor) {
    outputs_.push_back(tensor);
    outputs_.back()->SetGraphOutput();
}

void SpineGraph::AddGraphInitializers(SpineTensor * tensor) {
    auto * registered = GetSpineTensor(tensor->Name());
    if (registered && registered->isInitializer_) {
        return;
    }
    SPINE_EXPECT(registered == tensor, "Initializer must belong to this graph: {}", tensor->Name());
    initializers_.push_back(tensor);
    tensor->isInitializer_ = true;
    if (!tensor->IsConstant()) {
        tensor->SetConstant();
    }
}

namespace {
void ReorderTensorPorts(std::vector<SpineTensor *> & ports, const std::vector<std::string> & order) {
    if (ports.size() != order.size() || ports.size() < 2) {
        return;
    }
    std::unordered_map<std::string, SpineTensor *> by_name;
    by_name.reserve(ports.size());
    for (auto * tensor : ports) {
        if (!tensor || !by_name.emplace(tensor->Name(), tensor).second) {
            return;
        }
    }
    std::vector<SpineTensor *> reordered;
    reordered.reserve(order.size());
    for (const auto & name : order) {
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second == nullptr) {
            return;
        }
        reordered.push_back(it->second);
        it->second = nullptr;
    }
    ports = std::move(reordered);
}
}  // namespace

void SpineGraph::ReorderGraphInputs(const std::vector<std::string> & order) {
    ReorderTensorPorts(inputs_, order);
}

void SpineGraph::ReorderGraphOutputs(const std::vector<std::string> & order) {
    ReorderTensorPorts(outputs_, order);
}

void SpineGraph::RemoveNode(size_t node_index) {
    graph_nodes_[node_index].reset(nullptr);
}

void SpineGraph::RemoveTensor(const std::string & tensor_name) {
    inputs_.erase(
        std::remove_if(inputs_.begin(), inputs_.end(), [=](SpineTensor * t) { return t->Name() == tensor_name; }),
        inputs_.end());
    initializers_.erase(std::remove_if(initializers_.begin(), initializers_.end(),
                                       [=](SpineTensor * t) { return t->Name() == tensor_name; }),
                        initializers_.end());
    initializer_data_.erase(tensor_name);
    graph_tensors_.erase(tensor_name);
}

void SpineGraph::AddTensor(std::unique_ptr<SpineTensor> new_tensor) {
    if (!graph_tensors_.count(new_tensor->Name())) {
        graph_tensors_.emplace(new_tensor->Name(), std::move(new_tensor));
    } else {
        SPINE_THROW_EX("tensor exists, modify or delete first before inseting");
    }
}

void SpineGraph::AddNode(std::unique_ptr<SpineNode> new_node) {
    auto index = graph_nodes_.size();
    graph_nodes_.emplace_back(std::move(new_node));
    graph_nodes_.back()->Index() = index;
}

void SpineGraph::ToProto(ONNX_NAMESPACE::GraphProto & graph_proto) {
    ToProto(graph_proto, true);
}

void SpineGraph::ToProto(ONNX_NAMESPACE::GraphProto & graph_proto, bool include_value_info) {
    graph_proto.set_name(graph_name_);
    graph_proto.set_doc_string("SpineSubgraph Export");

    for (auto * input : inputs_) {
        if (input->IsConstant()) {
            ;
        } else {
            auto * input_proto = graph_proto.mutable_input()->Add();
            if (include_value_info) {
                FillValueInfoFromTensor(input, input_proto);
            } else {
                input_proto->set_name(input->Name());
            }
        }
    }

    for (auto * output : outputs_) {
        auto * output_proto = graph_proto.mutable_output()->Add();
        if (include_value_info) {
            FillValueInfoFromTensor(output, output_proto);
        } else {
            output_proto->set_name(output->Name());
        }
    }

    auto indices = GetSpineNodesInTopologicalOrder();
    for (auto index : indices) {
        auto * node_proto = graph_proto.mutable_node()->Add();
        GetSpineNode(index)->ToProto(*node_proto);
    }

    if (include_value_info) {
        std::unordered_set<std::string> graph_io_names;
        for (auto * input : inputs_) {
            if (!input->IsConstant()) {
                graph_io_names.insert(input->Name());
            }
        }
        for (auto * output : outputs_) {
            graph_io_names.insert(output->Name());
        }

        for (const auto & tensor_pair : graph_tensors_) {
            const auto & tensor_name = tensor_pair.first;
            auto *       tensor      = tensor_pair.second.get();
            if (tensor == nullptr || !tensor->Exists()) {
                continue;
            }
            if (graph_io_names.count(tensor_name) > 0) {
                continue;
            }
            auto * value_info = graph_proto.mutable_value_info()->Add();
            FillValueInfoFromTensor(tensor, value_info);
        }
    }
}

void SpineGraph::SetDumpModelProto(ONNX_NAMESPACE::ModelProto model_proto) {
    dump_model_proto_     = std::move(model_proto);
    has_dump_model_proto_ = true;
}

void SpineGraph::DumpGraph(const std::string & dump_path, bool include_value_info) {
    ONNX_NAMESPACE::ModelProto model_proto;
    if (has_dump_model_proto_) {
        model_proto = dump_model_proto_;
    }

    ToProto(*model_proto.mutable_graph(), include_value_info);
    model_proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

    std::ofstream dump_file(dump_path, std::ios::binary | std::ios::out);
    SPINE_EXPECT(dump_file.is_open(), "Failed to open dump file for writing: " + dump_path);

    SPINE_EXPECT(model_proto.SerializeToOstream(&dump_file), "Failed to serialize graph to ONNX file: " + dump_path);
}

bool SpineGraph::Validate(std::string * error) const {
    // Present inputs and outputs must exist in the graph's tensor map.
    // Optional arguments retain their empty slots in both directions.
    for (size_t i = 0; i < graph_nodes_.size(); ++i) {
        const auto & node = graph_nodes_[i];
        if (!node) {
            continue;
        }

        for (size_t j = 0; j < node->inputs_.size(); ++j) {
            auto * t = node->inputs_[j];
            if (t == nullptr) {
                continue;  // optional input
            }
            if (graph_tensors_.find(t->Name()) == graph_tensors_.end()) {
                if (error) {
                    *error = "Node " + node->name_ + " (index " + std::to_string(i) + ") input " + std::to_string(j) +
                             " tensor '" + t->Name() + "' not found in graph tensor map";
                }
                return false;
            }
        }

        for (size_t j = 0; j < node->outputs_.size(); ++j) {
            auto * t = node->outputs_[j];
            if (t == nullptr) {
                continue;  // optional output
            }
            if (graph_tensors_.find(t->Name()) == graph_tensors_.end()) {
                if (error) {
                    *error = "Node " + node->name_ + " (index " + std::to_string(i) + ") output " + std::to_string(j) +
                             " tensor '" + t->Name() + "' not found in graph tensor map";
                }
                return false;
            }
        }
    }
    return true;
}

bool SpineGraph::EraseTensorIfUnreferenced(const std::string & tensor_name) {
    auto it = graph_tensors_.find(tensor_name);
    if (it == graph_tensors_.end()) {
        return false;
    }

    auto * tensor = it->second.get();
    if (!tensor) {
        return false;
    }

    // Check if any node uses this tensor as input or output.
    for (auto & node : graph_nodes_) {
        if (!node) {
            continue;
        }
        for (auto * input : node->inputs_) {
            if (input == tensor) {
                return false;
            }
        }
        for (auto * output : node->outputs_) {
            if (output == tensor) {
                return false;
            }
        }
    }

    // Check graph inputs.
    for (auto * input : inputs_) {
        if (input == tensor) {
            return false;
        }
    }

    // Check graph outputs.
    for (auto * output : outputs_) {
        if (output == tensor) {
            return false;
        }
    }

    // Check graph initializers.
    if (IsInitializer(tensor_name)) {
        return false;
    }

    initializer_data_.erase(tensor_name);
    graph_tensors_.erase(it);
    return true;
}

}  // namespace spacemit::framework
