// Copyright (c) 2023 SpacemiT. All rights reserved.
// Copyright(C) 2021 Intel Corporation
// Licensed under the MIT License

#pragma once

#include "framework/constant_buffer.h"
#include "utils/utils.h"

#include <functional>
#include <onnx/onnx_pb.h>
#include <optional>
#include <string_view>

#include "spacemit_ep_core.h"

namespace spacemit::framework {

using ::spacemit::core::SpineDims;

using NodeAttributes = std::map<std::string, ONNX_NAMESPACE::AttributeProto>;

// ONNX semantic domains understood by graph import and capability checks.
inline constexpr const char * kOnnxDomain           = "";
inline constexpr const char * kOnnxDomainAlias      = "ai.onnx";
inline constexpr const char * kMSDomain             = "com.microsoft";
inline constexpr const char * kMSInternalNHWCDomain = "com.ms.internal.nhwc";

// Owned graph and dispatch metadata. Shape may contain unresolved extents.
// Strides count elements as in DLPack. An empty stride vector means compact.
struct SpineTensorInfo {
    SpineTensorInfo() = default;

    SpineTensorInfo(DLDataType type, SpineDims dims, SpineDims strides = {}) :
        dtype(type),
        shape(std::move(dims)),
        element_strides(std::move(strides)) {}

    // Returns kSpineDynamicDim for an unresolved shape and zero for a missing record.
    int64_t ElementCount() const;
    // Logical bytes for resolved, typed metadata. Physical span belongs to its layout.
    int64_t GetMemSize() const;

    void Clear() {
        dtype = core::dtype::kUndefined;
        shape.clear();
        element_strides.clear();
    }

    DLDataType dtype{ core::dtype::kUndefined };
    SpineDims  shape;
    SpineDims  element_strides;
};

// Owns compact graph I/O metadata and borrows payload. View() has a stable
// address. Its borrowed shape array remains valid until Reset, Clear, or destruction.
class SpineGraphIOTensor {
  public:
    SpineGraphIOTensor() = default;

    SpineGraphIOTensor(SpineTensorInfo info, void * data = nullptr) { Reset(std::move(info), data); }

    SpineGraphIOTensor(const SpineGraphIOTensor &)             = delete;
    SpineGraphIOTensor & operator=(const SpineGraphIOTensor &) = delete;
    void                 Reset(SpineTensorInfo info, void * data = nullptr);
    void                 Clear();
    void                 SetBufferRaw(void * data, size_t capacity);

    void * GetBufferRaw() const { return view_.data; }

    size_t GetBufferRawSize() const { return capacity_; }

    bool IsPresent() const { return present_; }

    const DLTensor & View() const { return view_; }

    const SpineTensorInfo & Info() const { return info_; }

  private:
    SpineTensorInfo info_;
    DLTensor        view_{};
    size_t          capacity_{ 0 };
    bool            present_{ false };
};

class SpineNode;

class SpineNodeArg {
  public:
    SpineNodeArg(SpineNode * node, size_t index, bool is_output) : node_(node), index_(index), is_output_(is_output) {};
    SpineNodeArg() = default;

    SpineNode * GetNode() { return node_; };

    const SpineNode * GetNode() const { return node_; };

    size_t GetIndex() const { return index_; };

    bool IsOutput() const { return is_output_; };

    bool Exists() const { return node_ != nullptr; };

    bool operator==(const SpineNodeArg & e) const {
        return node_ == e.node_ && index_ == e.index_ && is_output_ == e.is_output_;
    };

  private:
    SpineNode * node_      = nullptr;
    size_t      index_     = std::numeric_limits<size_t>::max();
    bool        is_output_ = false;
};

class SpineTensor {
  public:
    SpineTensor(std::string name);
    SpineTensor() = default;

    bool operator==(const SpineTensor & other) { return this == &other; }

    bool operator!=(const SpineTensor & other) { return this != &other; }

    const std::string &                      Name() const;
    SpineDims                                Dim() const;
    // Read the same metadata as Dim() without allocating a vector. Rank()
    // is zero for both a scalar and an unknown rank. Check HasKnownRank()
    // when the distinction matters.
    size_t                                   Rank() const;
    int64_t                                  DimAt(size_t axis) const;
    bool                                     HasKnownRank() const;
    // Original ONNX shape, including symbolic dimension names.
    const ONNX_NAMESPACE::TensorShapeProto * GetShape() const;
    // Preserve declared logical rank when extracting tensors into a region.
    void                                     CopyDeclaredTypeFrom(const SpineTensor & source);
    void                                     SetDeclaredType(ONNX_NAMESPACE::TypeProto type);

    const ONNX_NAMESPACE::TypeProto * GetDeclaredType() const { return arg_type_proto_.get(); }

    DLDataType Type() const;

    // An explicitly empty shape is rank zero. Leave the shape unset for unknown rank.
    void SetDim(SpineDims dims) { explicit_shape_ = std::move(dims); }

    void SetType(const DLDataType type) { explicit_dtype_ = type; }

    void SetRuntimeMeta(const SpineDims & dims, DLDataType type) { runtime_info_ = SpineTensorInfo(type, dims); }

    void ClearRuntimeMeta() { runtime_info_.Clear(); }

    // Check whether the tensor is dynamic, e.g. contains unspecified dimension
    bool IsDynamic() const;
    // Check whether the tensor is constant initializer
    bool IsConstant() const;

    void SetConstant(bool value = true) { isConstant_ = value; };

    // An omitted optional port has no tensor name.
    bool Exists() const;

    std::vector<SpineNodeArg> & GetConsumers() { return consumers_; };

    SpineNodeArg & GetProducer() { return producer_; };

    const SpineNodeArg & GetProducer() const { return producer_; };

    void SetProducer(const SpineNodeArg & arg);
    void ResetProducer();
    void AddConsumer(const SpineNodeArg & arg);
    void RemoveConsumer(const SpineNodeArg & arg);

    void SetGraphOutput() { isGraphOutput_ = true; }

    bool IsGraphOutput() { return isGraphOutput_; }

    static DLDataType ConvertToDType(int data_type);
    static int        ConvertToOnnxDataType(DLDataType type);

  private:
    friend class SpineGraph;

    const SpineDims * ShapeOverride() const;

    // Runtime metadata overrides the imported type until ClearRuntimeMeta().
    std::optional<SpineDims> explicit_shape_;
    DLDataType               explicit_dtype_{ core::dtype::kUndefined };
    DLDataType               declared_dtype_{ core::dtype::kUndefined };
    SpineTensorInfo          runtime_info_;

    std::string                                tensor_name_;
    std::unique_ptr<ONNX_NAMESPACE::TypeProto> arg_type_proto_;
    // a tensor can have no producer (input.initializer) or no consumer (output for subgraph)
    SpineNodeArg                               producer_;
    std::vector<SpineNodeArg>                  consumers_;
    bool                                       isConstant_{ false };
    bool                                       isGraphOutput_{ false };
    // Only the owning graph can register an initializer. A constant flag alone is not membership.
    bool                                       isInitializer_{ false };
};

class SpineNode {
  public:
    SpineNode() = default;

    bool operator==(const SpineNode & other) { return this == &other; }

    bool operator!=(const SpineNode & other) { return this != &other; }

    std::string &       Name();
    const std::string & Name() const;
    size_t &            Index();

    size_t Index() const { return index_; }

    std::string &          OpType();
    const std::string &    OpType() const;
    std::string &          OpDomain();
    const std::string &    OpDomain() const;
    SpineTensor &          Input(int index);
    const SpineTensor &    Input(int index) const;
    SpineTensor *          InputPtr(int index);
    const SpineTensor *    InputPtr(int index) const;
    size_t                 InputCount();
    size_t                 InputCount() const;
    SpineTensor &          Output(int index);
    const SpineTensor &    Output(int index) const;
    SpineTensor *          OutputPtr(int index);
    const SpineTensor *    OutputPtr(int index) const;
    size_t                 OutputCount();
    size_t                 OutputCount() const;
    NodeAttributes &       Attributes();
    const NodeAttributes & Attributes() const;

    void AddAttribute(const std::string & name, const std::string & value);
    void AddAttribute(const std::string & name, const float value);
    void AddAttribute(const std::string & name, const int value);
    void AddAttribute(const std::string & name, const std::vector<int> & value);
    void AddAttribute(const std::string & name, const SpineDims & value);
    void AddAttribute(const std::string & name, const std::vector<float> & value);

    std::vector<SpineTensor *> & Inputs();
    std::vector<SpineTensor *> & Outputs();

    const std::vector<SpineTensor *> & Inputs() const { return inputs_; }

    const std::vector<SpineTensor *> & Outputs() const { return outputs_; }

    std::vector<const SpineNode *> GetInputNodes() const;
    std::vector<const SpineNode *> GetOutputNodes() const;
    int                            SinceVersion() const;

    void SetSinceVersion(int version) { since_version_ = version; }

    void                        AppendPostOpIndex(size_t index);
    const std::vector<size_t> & GetPostOpsIndex();

    // Semantic folding hint. The executing backend validates immutable inputs.
    void SetFoldConstantCandidate(bool fold_constant_candidate) { fold_constant_candidate_ = fold_constant_candidate; }

    bool IsFoldConstantCandidate() const { return fold_constant_candidate_; }

    void ToProto(ONNX_NAMESPACE::NodeProto & node_proto);

  private:
    friend class SpineGraph;

    int                             since_version_{ 0 };
    std::vector<SpineTensor *>      inputs_;
    std::vector<SpineTensor *>      outputs_;
    static SpineTensor              empty_tensor_;
    std::string                     name_;  // node can have empty/duplicate name, rely on index instead
    std::string                     op_type_;
    std::string                     op_domain_;
    size_t                          index_ = std::numeric_limits<size_t>::max();
    std::unique_ptr<NodeAttributes> attr_  = std::make_unique<NodeAttributes>();
    std::vector<size_t>             postops_index_;
    bool                            fold_constant_candidate_{ false };
};

class SpineGraph {
  public:
    struct SourceMetadata {
        int64_t                        ir_version{ ONNX_NAMESPACE::Version::IR_VERSION };
        std::map<std::string, int64_t> operator_sets;
        bool                           has_activation_quant{ false };
    };

    using InitializerReader = std::function<const ONNX_NAMESPACE::TensorProto *()>;

    struct Initializer {
        std::shared_ptr<const ONNX_NAMESPACE::TensorProto> data;
        bool                                               is_constant{ false };
        // A compatibility reader materializes parameters only when a consumer needs a proto.
        InitializerReader                                  read{};

        // A compile-only view into a frontend's numeric initializer. This
        // view must be retired before publishing the execution state.
        std::optional<std::string_view> borrowed;

        SpineTensorInfo  GetTensorInfo() const;
        std::string_view RawData() const;
        ConstantBuffer   Buffer() const;
    };

    SpineGraph(const SpineGraph & other);
    SpineGraph();
    std::vector<SpineNode *>   GetSpineNodes() const;
    SpineNode *                GetSpineNode(size_t node_index) const;
    SpineTensor *              GetSpineTensor(const std::string & tensor_name) const;
    size_t                     GetMaxNodeIndex() const;
    std::vector<size_t>        GetSpineNodesInTopologicalOrder() const;
    std::vector<SpineTensor *> GetGraphInputs() const;
    std::vector<SpineTensor *> GetGraphOutputs() const;
    std::vector<SpineTensor *> GetGraphInitializers() const;
    // True if `name` is in the graph's initializer list. Use this instead of
    // SpineTensor::IsConstant() when distinguishing immutable source payloads
    // from runtime/default inputs. Initializer-list membership is authoritative.
    bool                       IsInitializer(const std::string & name) const;
    bool                       HasInitializer(const std::string & name) const;

    bool IsConstantInitializer(const std::string & name) const { return IsInitializer(name); }

    void AddBorrowedInitializer(std::shared_ptr<ONNX_NAMESPACE::TensorProto> metadata, std::string_view bytes);
    void AddInitializerData(std::shared_ptr<const ONNX_NAMESPACE::TensorProto> data, bool is_constant);
    void AddDeferredInitializer(SpineTensor & tensor, InitializerReader read);
    const Initializer *                 GetInitializer(const std::string & name) const;
    const ONNX_NAMESPACE::TensorProto * GetConstantInitializer(const std::string & name) const;
    bool GetInitializedTensor(const std::string & name, const ONNX_NAMESPACE::TensorProto *& value) const;

    const std::map<std::string, Initializer> & Initializers() const { return initializer_data_; }

    void CopyInitializerFrom(const SpineGraph & source, const std::string & name);
    void ReleaseCompileTimeInitializerData();

    SourceMetadata & Source() { return source_; }

    const SourceMetadata & Source() const { return source_; }

    void AddGraphInputs(SpineTensor *);
    void AddGraphOutputs(SpineTensor *);
    void AddGraphInitializers(SpineTensor *);
    void ReorderGraphInputs(const std::vector<std::string> & order);
    void ReorderGraphOutputs(const std::vector<std::string> & order);
    // check whether the subgraph is dynamic
    void TopoSort();
    bool IsDynamic();
    void AddNode(std::unique_ptr<SpineNode> new_node);
    void RemoveNode(size_t node_index);
    void AddTensor(std::unique_ptr<SpineTensor> new_tensor);
    void RemoveTensor(const std::string & tensor_name);

    std::string & Name() { return graph_name_; }

    const std::string & Name() const { return graph_name_; }

    void SetName(const std::string & name) { graph_name_ = name; }

    void ToProto(ONNX_NAMESPACE::GraphProto & graph_proto);

    void ToProto(ONNX_NAMESPACE::GraphProto & graph_proto, bool include_value_info);

    /// Stores the model-level metadata (IR version, opset imports, producer info) needed
    /// when dumping a subgraph to an ONNX file. The engine no longer holds an
    /// onnxruntime::Model, which is a private ORT type.
    void SetDumpModelProto(ONNX_NAMESPACE::ModelProto model_proto);

    void DumpGraph(const std::string & dump_path, bool include_value_info = true);

    /// Validate graph structure and write an error message on failure.
    /// Returns true if the graph is valid.
    bool Validate(std::string * error) const;

    /// Erase a tensor if it is not referenced by any node, graph input, or
    /// graph output. Returns true if the tensor was erased.
    bool EraseTensorIfUnreferenced(const std::string & tensor_name);

  private:
    // graph owns all nodes
    std::vector<std::unique_ptr<SpineNode>>                       graph_nodes_;
    std::vector<size_t>                                           nodes_in_topological_order_;
    // graph owns all tensors
    std::unordered_map<std::string, std::unique_ptr<SpineTensor>> graph_tensors_;

    std::vector<SpineTensor *>         inputs_;
    std::vector<SpineTensor *>         outputs_;
    std::vector<SpineTensor *>         initializers_;
    std::string                        graph_name_;
    bool                               is_dynamic_{ false };
    ONNX_NAMESPACE::ModelProto         dump_model_proto_;
    bool                               has_dump_model_proto_ = false;
    SourceMetadata                     source_;
    std::map<std::string, Initializer> initializer_data_;
};

}  // namespace spacemit::framework
