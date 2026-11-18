// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_tensor.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "utils/cnpy.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;

using ::spacemit::core::SpineDType;

void SpineOperatorPackedTensor::GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                     SpineNode *                       node) {
    scale              = subgraph_executor.GetMemory(node->Input(1));
    auto & scale_shape = scale->tensor_info.shape;

    scale_size = std::accumulate(scale_shape.begin(), scale_shape.end(), 1, std::multiplies<int64_t>());

    // per-tensor quantization
    if (scale_size == 1) {
        per_tensor = true;
    } else {
        per_tensor = false;
    }

    if (scale->GetBufferRaw() != nullptr) {
        scale_value = scale->GetBuffer<float>()[0];
    }

    if (node->InputCount() == 3) {
        zero_point      = subgraph_executor.GetMemory(node->Input(2));
        zero_point_size = std::accumulate(zero_point->tensor_info.shape.begin(), zero_point->tensor_info.shape.end(), 1,
                                          std::multiplies<int64_t>());
        if (zero_point->GetBufferRaw() != nullptr) {
            if (zero_point->tensor_info.data_type == SpineDType::kInt8) {
                zero_point_value = zero_point->GetBuffer<int8_t>()[0];
            } else if (zero_point->tensor_info.data_type == SpineDType::kUInt8) {
                zero_point_value = zero_point->GetBuffer<uint8_t>()[0];
            } else if (zero_point->tensor_info.data_type == SpineDType::kInt32) {
                zero_point_value = zero_point->GetBuffer<int32_t>()[0];
            } else {
                throw std::invalid_argument("Unsupported zero point type");
            }
        }
    }
}

void SpineOperatorPackedTensor::SaveToTxt(std::string dirname, std::string filename) {
    constexpr size_t per_line_size = 16;
    if (tensor->GetBufferRaw() != nullptr) {
        std::replace(filename.begin(), filename.end(), '/', '_');
        if (!dirname.empty()) {
            if (!std::filesystem::exists(dirname)) {
                std::filesystem::create_directory(dirname);
            }

            filename = dirname + "/" + filename;
        }

        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "can not open file " << filename << std::endl;
            return;
        }
        auto &  tensor_shape = tensor->tensor_info.shape;
        int64_t element_size = std::accumulate(tensor_shape.begin(), tensor_shape.end(), 1, std::multiplies<int64_t>());

        if (tensor->tensor_info.data_type == SpineDType::kFloat32) {
            auto * value_list = tensor->GetBuffer<float>();
            for (size_t i = 0; i < element_size; i += per_line_size) {
                for (size_t j = 0; j < std::min(size_t(per_line_size), element_size - i); j++) {
                    file << value_list[i + j] << "    ";
                }
                file << "\n";
            }
        } else if (tensor->tensor_info.data_type == SpineDType::kInt8) {
            auto * value_list = tensor->GetBuffer<int8_t>();
            for (size_t i = 0; i < element_size; i += per_line_size) {
                for (size_t j = 0; j < std::min(size_t(per_line_size), element_size - i); j++) {
                    file << (int) value_list[i + j] << "    ";
                }
                file << "\n";
            }
        }

        file.close();
    }
}

void SpineOperatorPackedTensor::SaveToBin(std::string dirname, std::string filename) {
    if (tensor->GetBufferRaw() != nullptr) {
        std::replace(filename.begin(), filename.end(), '/', '_');
        if (!dirname.empty()) {
            if (!std::filesystem::exists(dirname)) {
                std::filesystem::create_directory(dirname);
            }

            filename = dirname + "/" + filename;
        }
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "can not open file " << filename << std::endl;
            return;
        }
        auto &  tensor_shape      = tensor->tensor_info.shape;
        int64_t element_byte_size = ::spacemit::core::SpineDTypeToBytes(tensor->tensor_info.data_type);
        int64_t element_size = std::accumulate(tensor_shape.begin(), tensor_shape.end(), 1, std::multiplies<int64_t>());

        file.write(reinterpret_cast<const char *>(tensor->GetBufferRaw()), element_size * element_byte_size);

        file.close();
    }
}

void SpineOperatorPackedTensor::SaveToNpy(std::string dirname, std::string filename, std::string packed_tensor_name) {
    if (tensor->GetBufferRaw() != nullptr) {
        std::replace(filename.begin(), filename.end(), '/', '_');
        if (!dirname.empty()) {
            if (!std::filesystem::exists(dirname)) {
                std::filesystem::create_directory(dirname);
            }

            filename = dirname + "/" + filename;
        }

        std::vector<size_t> shape;
        shape.reserve(tensor->tensor_info.shape.size());
        std::copy(tensor->tensor_info.shape.begin(), tensor->tensor_info.shape.end(), std::back_inserter(shape));
        if (tensor->tensor_info.data_type == SpineDType::kFloat32) {
            cnpy::npy_save(filename, tensor->GetBuffer<float>(), shape, "w");
        } else if (tensor->tensor_info.data_type == SpineDType::kInt8) {
            cnpy::npy_save(filename, tensor->GetBuffer<char>(), shape, "w");
        } else if (tensor->tensor_info.data_type == SpineDType::kUInt8) {
            cnpy::npy_save(filename, tensor->GetBuffer<unsigned char>(), shape, "w");
        } else if (tensor->tensor_info.data_type == SpineDType::kInt16) {
            cnpy::npy_save(filename, tensor->GetBuffer<short>(), shape, "w");
        } else if (tensor->tensor_info.data_type == SpineDType::kInt32) {
            cnpy::npy_save(filename, tensor->GetBuffer<int>(), shape, "w");
        } else if (tensor->tensor_info.data_type == SpineDType::kFloat16) {
            cnpy::npy_save(filename, tensor->GetBuffer<int16_t>(), shape, "w");
        }
    }

    if (packed_tensor_name != "" && tensor->GetPackedBufferRaw() != nullptr) {
        std::replace(packed_tensor_name.begin(), packed_tensor_name.end(), '/', '_');
        if (!dirname.empty()) {
            if (!std::filesystem::exists(dirname)) {
                std::filesystem::create_directory(dirname);
            }

            packed_tensor_name = dirname + "/" + packed_tensor_name;
        }

        std::vector<size_t> shape;
        shape.reserve(tensor->packed_tensor_info.shape.size());
        std::copy(tensor->packed_tensor_info.shape.begin(), tensor->packed_tensor_info.shape.end(),
                  std::back_inserter(shape));
        if (tensor->packed_tensor_info.data_type == SpineDType::kFloat32) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<float>(), shape, "w");
        } else if (tensor->packed_tensor_info.data_type == SpineDType::kInt8) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<char>(), shape, "w");
        } else if (tensor->packed_tensor_info.data_type == SpineDType::kUInt8) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<unsigned char>(), shape, "w");
        } else if (tensor->packed_tensor_info.data_type == SpineDType::kInt16) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<short>(), shape, "w");
        } else if (tensor->packed_tensor_info.data_type == SpineDType::kInt32) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<int>(), shape, "w");
        } else if (tensor->packed_tensor_info.data_type == SpineDType::kFloat16) {
            cnpy::npy_save(packed_tensor_name, tensor->GetPackedBuffer<int16_t>(), shape, "w");
        }
    }
}
}  // namespace spacemit::operators
