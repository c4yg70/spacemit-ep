// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "tensor.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace spacemit::testing {
namespace {

struct Dtype {
    const char * name;
    const char * descr;
    size_t       bytes;
};

constexpr Dtype kDtypes[] = {
    { "f16",  "<f2", 2 },
    { "f32",  "<f4", 4 },
    { "f64",  "<f8", 8 },
    { "i8",   "|i1", 1 },
    { "u8",   "|u1", 1 },
    { "bool", "|b1", 1 },
    { "u16",  "<u2", 2 },
    { "u32",  "<u4", 4 },
    { "u64",  "<u8", 8 },
    { "i16",  "<i2", 2 },
    { "i32",  "<i4", 4 },
    { "i64",  "<i8", 8 },
};

const Dtype & Lookup(const std::string & name) {
    for (const auto & dtype : kDtypes) {
        if (name == dtype.name) {
            return dtype;
        }
    }
    throw std::runtime_error("Unsupported tensor dtype: " + name);
}

std::string ParseDtype(const std::string & descr) {
    for (const auto & dtype : kDtypes) {
        if (descr == dtype.descr || (dtype.bytes == 1 && descr == "<" + std::string(dtype.descr + 1))) {
            return dtype.name;
        }
    }
    throw std::runtime_error("Unsupported NPY descr: " + descr);
}

size_t ByteCount(const Tensor & tensor) {
    const size_t count = ElementCount(tensor.shape);
    const size_t width = ElementSize(tensor.dtype);
    if (count > std::numeric_limits<size_t>::max() / width) {
        throw std::runtime_error("Tensor byte count overflows size_t");
    }
    return count * width;
}

void Validate(const Tensor & tensor) {
    if (tensor.data.size() != ByteCount(tensor)) {
        throw std::runtime_error("Tensor payload size does not match dtype and shape");
    }
}

// Parse the small Python-literal subset defined by the NPY header format.
// Full consumption prevents malformed shapes, duplicate keys and hidden fields.
class HeaderParser {
  public:
    explicit HeaderParser(const std::string & text) : text_(text) {}

    Tensor Parse() {
        Tensor result;
        bool   descr = false, order = false, shape = false;
        Expect('{');
        while (!Take('}')) {
            const auto key = String();
            Expect(':');
            if (key == "descr" && !descr) {
                result.dtype = ParseDtype(String());
                descr        = true;
            } else if (key == "fortran_order" && !order) {
                Skip();
                if (text_.compare(pos_, 5, "False") != 0) {
                    throw std::runtime_error("NPY requires fortran_order=False");
                }
                pos_ += 5;
                order = true;
            } else if (key == "shape" && !shape) {
                result.shape = Shape();
                shape        = true;
            } else {
                throw std::runtime_error("Unknown or duplicate NPY header key: " + key);
            }
            if (Take('}')) {
                break;
            }
            Expect(',');
        }
        Skip();
        if (pos_ != text_.size() || !descr || !order || !shape) {
            throw std::runtime_error("Malformed or incomplete NPY header");
        }
        return result;
    }

  private:
    void Skip() {
        while (pos_ < text_.size() &&
               (text_[pos_] == ' ' || text_[pos_] == '\t' || text_[pos_] == '\n' || text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool Take(char token) {
        Skip();
        if (pos_ < text_.size() && text_[pos_] == token) {
            ++pos_;
            return true;
        }
        return false;
    }

    void Expect(char token) {
        if (!Take(token)) {
            throw std::runtime_error("Malformed NPY header: expected " + std::string(1, token));
        }
    }

    std::string String() {
        Skip();
        if (pos_ == text_.size() || (text_[pos_] != '\'' && text_[pos_] != '"')) {
            throw std::runtime_error("NPY header requires a quoted string");
        }
        const char   quote = text_[pos_++];
        const size_t start = pos_;
        while (pos_ < text_.size() && text_[pos_] != quote) {
            if (text_[pos_] == '\\' || static_cast<unsigned char>(text_[pos_]) < 32) {
                throw std::runtime_error("Unsupported escape or control character in NPY header");
            }
            ++pos_;
        }
        if (pos_ == text_.size()) {
            throw std::runtime_error("Unterminated NPY header string");
        }
        return text_.substr(start, pos_++ - start);
    }

    std::vector<int64_t> Shape() {
        std::vector<int64_t> shape;
        Expect('(');
        while (!Take(')')) {
            Skip();
            int64_t      dimension = 0;
            const size_t start     = pos_;
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                const int digit = text_[pos_++] - '0';
                if (dimension > (std::numeric_limits<int64_t>::max() - digit) / 10) {
                    throw std::runtime_error("NPY dimension overflows int64");
                }
                dimension = dimension * 10 + digit;
            }
            if (pos_ == start || (pos_ - start > 1 && text_[start] == '0')) {
                throw std::runtime_error("NPY dimensions must be nonnegative integers");
            }
            shape.push_back(dimension);
            if (Take(')')) {
                if (shape.size() == 1) {
                    throw std::runtime_error("One-dimensional NPY shape requires a tuple comma");
                }
                break;
            }
            Expect(',');
        }
        ElementCount(shape);
        return shape;
    }

    const std::string & text_;
    size_t              pos_ = 0;
};

uint64_t ReadLittle(const uint8_t * bytes, size_t width) {
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i) {
        value |= uint64_t(bytes[i]) << (8 * i);
    }
    return value;
}

void Read(std::ifstream & stream, void * bytes, size_t size) {
    if (size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) ||
        !stream.read(static_cast<char *>(bytes), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Truncated NPY file or read failure");
    }
}

double FloatAt(const Tensor & tensor, size_t index) {
    const size_t   width = ElementSize(tensor.dtype);
    const uint64_t bits  = ReadLittle(tensor.data.data() + index * width, width);
    if (tensor.dtype == "f16") {
        const unsigned exponent = (bits >> 10) & 31;
        const unsigned fraction = bits & 1023;
        double         value;
        if (exponent == 31) {
            value = fraction ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
        } else {
            value = exponent ? std::ldexp(1.0 + fraction / 1024.0, static_cast<int>(exponent) - 15) :
                               std::ldexp(static_cast<double>(fraction), -24);
        }
        return bits & 0x8000 ? -value : value;
    }
    if (tensor.dtype == "f32") {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE binary32 required");
        const uint32_t word = static_cast<uint32_t>(bits);
        float          value;
        std::memcpy(&value, &word, sizeof(value));
        return value;
    }
    if (tensor.dtype == "f64") {
        static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559, "IEEE binary64 required");
        double value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    throw std::runtime_error("Floating tensor required");
}

long double IntegerAt(const Tensor & tensor, size_t index) {
    const size_t   width = ElementSize(tensor.dtype);
    const uint64_t bits  = ReadLittle(tensor.data.data() + index * width, width);
    if (tensor.dtype[0] != 'i' || !(bits & (uint64_t(1) << (width * 8 - 1)))) {
        return static_cast<long double>(bits);
    }
    const uint64_t mask = std::numeric_limits<uint64_t>::max() >> (64 - width * 8);
    // Avoid implementation-defined unsigned-to-signed conversion and INT64_MIN negation.
    return -1 - static_cast<int64_t>((~bits) & mask);
}

}  // namespace

size_t ElementSize(const std::string & dtype) {
    return Lookup(dtype).bytes;
}

size_t ElementCount(const std::vector<int64_t> & shape) {
    bool empty = false;
    for (const int64_t dimension : shape) {
        if (dimension < 0) {
            throw std::runtime_error("Tensor dimensions must be nonnegative");
        }
        empty |= dimension == 0;
    }
    size_t count = empty ? 0 : 1;
    for (const int64_t dimension : shape) {
        if (count != 0 && static_cast<uint64_t>(dimension) > std::numeric_limits<size_t>::max() / count) {
            throw std::runtime_error("Tensor shape overflows size_t");
        }
        count *= static_cast<size_t>(dimension);
    }
    return count;
}

std::map<size_t, std::filesystem::path> IndexedNpyFiles(const std::filesystem::path & dir, const std::string & prefix) {
    std::map<size_t, std::filesystem::path> files;
    for (const auto & entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().stem().string();
        if (entry.path().extension() != ".npy" || name.rfind(prefix, 0) != 0) {
            continue;
        }
        size_t     index  = 0;
        const auto end    = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + prefix.size(), end, index);
        if (parsed.ec != std::errc() || parsed.ptr != end || !entry.is_regular_file()) {
            throw std::runtime_error("Invalid indexed NPY file: " + entry.path().string());
        }
        if (!files.emplace(index, entry.path()).second) {
            throw std::runtime_error("Duplicate tensor index in " + dir.string());
        }
    }
    return files;
}

Tensor ReadNpy(const std::filesystem::path & path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) {
        throw std::runtime_error("Cannot open NPY: " + path.string());
    }
    const auto file_size = stream.tellg();
    if (file_size < 10) {
        throw std::runtime_error("Truncated NPY prefix: " + path.string());
    }
    stream.seekg(0);
    uint8_t prefix[8];
    Read(stream, prefix, sizeof(prefix));
    if (std::memcmp(prefix, "\x93NUMPY", 6) || (prefix[6] != 1 && prefix[6] != 2) || prefix[7] != 0) {
        throw std::runtime_error("Expected NPY v1.0 or v2.0: " + path.string());
    }
    const size_t length_size = prefix[6] == 1 ? 2 : 4;
    uint8_t      length[4]   = {};
    Read(stream, length, length_size);
    const uint64_t header_size = ReadLittle(length, length_size);
    const uint64_t offset      = 8 + length_size + header_size;
    if (!header_size || offset > static_cast<uint64_t>(file_size) || offset % 16 != 0 ||
        header_size > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("Invalid NPY header length");
    }
    std::string header(static_cast<size_t>(header_size), '\0');
    Read(stream, header.data(), header.size());
    if (header.back() != '\n') {
        throw std::runtime_error("NPY header must end with newline");
    }
    Tensor       tensor = HeaderParser(header).Parse();
    const size_t bytes  = ByteCount(tensor);
    if (static_cast<uint64_t>(file_size) - offset != bytes) {
        throw std::runtime_error("NPY payload size mismatch (truncated or trailing data)");
    }
    tensor.data.resize(bytes);
    if (bytes != 0) {
        Read(stream, tensor.data.data(), bytes);
    }
    if (tensor.dtype == "bool" &&
        std::any_of(tensor.data.begin(), tensor.data.end(), [](uint8_t value) { return value > 1; })) {
        throw std::runtime_error("Invalid boolean NPY payload");
    }
    if (stream.peek() != std::char_traits<char>::eof() || stream.bad()) {
        throw std::runtime_error("NPY has trailing bytes or read failure");
    }
    return tensor;
}

void WriteNpy(const std::filesystem::path & path, const Tensor & tensor) {
    Validate(tensor);
    std::string header =
        "{'descr': '" + std::string(Lookup(tensor.dtype).descr) + "', 'fortran_order': False, 'shape': (";
    for (const auto dimension : tensor.shape) {
        header += std::to_string(dimension) + ", ";
    }
    header += "), }";
    auto padded = [&](size_t prefix) {
        std::string result = header;
        result.append((64 - (prefix + result.size() + 1) % 64) % 64, ' ');
        result += '\n';
        return result;
    };
    std::string encoded  = padded(10);
    const bool  version2 = encoded.size() > std::numeric_limits<uint16_t>::max();
    if (version2) {
        encoded = padded(12);
    }
    if (encoded.size() > std::numeric_limits<uint32_t>::max() ||
        tensor.data.size() > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("NPY output exceeds format or stream size limits");
    }
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if (!stream) {
        throw std::runtime_error("Cannot create NPY: " + path.string());
    }
    stream.write("\x93NUMPY", 6);
    stream.put(version2 ? 2 : 1);
    stream.put(0);
    for (size_t i = 0; i < (version2 ? 4u : 2u); ++i) {
        stream.put(static_cast<char>((encoded.size() >> (8 * i)) & 255));
    }
    stream.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
    if (!tensor.data.empty()) {
        stream.write(reinterpret_cast<const char *>(tensor.data.data()),
                     static_cast<std::streamsize>(tensor.data.size()));
    }
    stream.close();
    if (!stream) {
        throw std::runtime_error("Failed writing NPY: " + path.string());
    }
}

Comparison Compare(const Tensor & actual, const Tensor & expected, double atol, double rtol) {
    const bool cosine_mode = std::isnan(atol) && std::isnan(rtol);
    if (!cosine_mode && !(std::isfinite(atol) && std::isfinite(rtol) && atol >= 0 && rtol >= 0)) {
        throw std::runtime_error("atol and rtol must both be nonnegative finite numbers or both nan");
    }
    if (cosine_mode) {
        // Keep mismatch counts meaningful as exact differences in cosine mode.
        atol = rtol = 0;
    }
    Validate(actual);
    Validate(expected);
    if (actual.dtype != expected.dtype || actual.shape != expected.shape) {
        throw std::runtime_error("Comparison requires identical tensor dtype and shape");
    }
    Comparison   result;
    const bool   floating     = actual.dtype[0] == 'f';
    const size_t count        = ElementCount(actual.shape);
    const size_t width        = ElementSize(actual.dtype);
    long double  actual_scale = 0, expected_scale = 0;
    for (size_t i = 0; i < count; ++i) {
        const long double a =
            floating ? static_cast<long double>(FloatAt(actual, i)) : static_cast<long double>(IntegerAt(actual, i));
        const long double e      = floating ? static_cast<long double>(FloatAt(expected, i)) :
                                              static_cast<long double>(IntegerAt(expected, i));
        const long double error  = std::abs(a - e);
        const bool        finite = std::isfinite(a) && std::isfinite(e);
        // Preserve exact integer comparison even where long double has only 53 bits.
        const bool        matches =
            floating ? finite && error <= atol + rtol * std::abs(e) :
                              std::memcmp(actual.data.data() + i * width, expected.data.data() + i * width, width) == 0;
        result.mismatches += !matches;
        result.nonfinite += !finite;
        result.max_abs = std::max(result.max_abs, finite ? error : std::numeric_limits<long double>::infinity());
        result.max_rel =
            std::max(result.max_rel,
                     error == 0 ? 0 : (e == 0 ? std::numeric_limits<long double>::infinity() : error / std::abs(e)));
        actual_scale   = std::max(actual_scale, std::abs(a));
        expected_scale = std::max(expected_scale, std::abs(e));
    }
    if (!result.nonfinite && actual_scale > 0 && expected_scale > 0) {
        long double dot = 0, aa = 0, ee = 0;
        for (size_t i = 0; i < count; ++i) {
            const long double a = (floating ? static_cast<long double>(FloatAt(actual, i)) :
                                              static_cast<long double>(IntegerAt(actual, i))) /
                                  actual_scale;
            const long double e = (floating ? static_cast<long double>(FloatAt(expected, i)) :
                                              static_cast<long double>(IntegerAt(expected, i))) /
                                  expected_scale;
            dot += a * e;
            aa += a * a;
            ee += e * e;
        }
        result.cosine = std::clamp(dot / std::sqrt(aa) / std::sqrt(ee), -1.0L, 1.0L);
    }
    result.passed = cosine_mode ? result.cosine >= 0.999L : result.mismatches == 0;
    return result;
}

void Normalize(Tensor & tensor, const std::vector<double> & mean, const std::vector<double> & scale) {
    Validate(tensor);
    if (tensor.dtype != "f32" || tensor.shape.empty() || tensor.data.empty()) {
        throw std::runtime_error("ImageNet inputs must be float32 NPY tensors");
    }
    size_t channels = std::max(mean.size(), scale.size());
    if (mean.empty() || scale.empty() || (mean.size() != 1 && mean.size() != channels) ||
        (scale.size() != 1 && scale.size() != channels)) {
        throw std::runtime_error("mean and scale must be scalar or have matching channel counts");
    }
    size_t stride = 1;
    if (channels > 1) {
        const auto & shape = tensor.shape;
        if (shape.size() != 3 && shape.size() != 4) {
            throw std::runtime_error("Per-channel normalization needs CHW/NCHW or HWC/NHWC input");
        }
        const size_t first         = shape.size() == 4 ? 1 : 0;
        const bool   channel_first = shape[first] == static_cast<int64_t>(channels);
        const bool   channel_last  = shape.back() == static_cast<int64_t>(channels);
        if (channel_first == channel_last) {
            throw std::runtime_error("Cannot unambiguously locate normalization channel axis");
        }
        if (channel_first) {
            for (size_t i = first + 1; i < shape.size(); ++i) {
                stride *= static_cast<size_t>(shape[i]);
            }
        }
    }
    for (size_t i = 0; i < ElementCount(tensor.shape); ++i) {
        const size_t channel = (i / stride) % channels;
        float        value   = static_cast<float>((FloatAt(tensor, i) - mean[mean.size() == 1 ? 0 : channel]) *
                                                  scale[scale.size() == 1 ? 0 : channel]);
        uint32_t     bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (size_t j = 0; j < 4; ++j) {
            tensor.data[i * 4 + j] = (bits >> (8 * j)) & 255;
        }
    }
}

std::vector<int> TopK(const Tensor & tensor, size_t k) {
    Validate(tensor);
    if (tensor.dtype[0] != 'f') {
        throw std::runtime_error("TopK requires a floating-point tensor");
    }
    const size_t count = ElementCount(tensor.shape);
    if (!k || k > count || count > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("TopK requires 0 < k <= element count <= INT_MAX");
    }
    std::vector<double> values(count);
    std::vector<int>    indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    for (size_t i = 0; i < count; ++i) {
        values[i] = FloatAt(tensor, i);
        if (!std::isfinite(values[i])) {
            throw std::runtime_error("TopK input contains NaN or infinity");
        }
    }
    std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                      [&](int a, int b) { return values[a] > values[b] || (values[a] == values[b] && a < b); });
    indices.resize(k);
    return indices;
}

}  // namespace spacemit::testing
