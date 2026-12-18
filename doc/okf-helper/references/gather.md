# Gather 条带内核

## spe_gather

- 状态为 `stable`，有显式实例。x86 上已验证 scalar 语义，硬件执行另行验证。
- 作用域为 `spekernel_ext`。
- 语义分类为布局转换中的索引复制。
- 公共声明、八个 scalar 实例、八个 RVV 实例和 artifact 选择结果一致。

### 架构

当请求的架构支持 RVV 且目标包声明具备 RVV 能力时，选择 `mlir::speir::spekernel_ext::rvv`，否则选择 `mlir::speir::spekernel_ext::scalar`。
目标能力可以独立于编译主机，描述交叉编译生成的 EPC 包。RVV 源码的编译和符号保留仍取决于本机构建是否启用 RVV。
选择器在派发前拒绝不支持的元素宽度和索引类型。

### 模板参数

- `element_bytes` 可为 1、2、4 或 8，表示不透明存储元素的字节数。内核不做浮点运算、类型转换或 NaN 规范化。
- `Index` 可为 `int32_t` 或 `int64_t`。两个命名空间都实例化了全部八种宽度与索引类型组合。

### API

```cpp
// The same declaration is available in spekernel_ext::rvv.
namespace mlir::speir::spekernel_ext::scalar {
template <size_t element_bytes, typename Index>
void spe_gather(const void* data, const void* indices, void* output,
                int64_t axis_extent, int64_t axis_stride,
                int64_t data_step, int64_t index_step,
                int64_t output_step, int64_t count);
}
```

三个指针已分别指向该输出条带对应的逻辑原点。`data` 在收集轴上的坐标为零，其余坐标由调用方预先计入。内核不会隐式叠加指针偏移。

- `axis_extent` 是收集轴的完整长度。
- `axis_stride`、`data_step` 和 `output_step` 以**数据元素**计，每个元素占 `element_bytes` 字节。
  `index_step` 以 **Index 元素**计，每个元素占 `sizeof(Index)` 字节。
- 每处理一个输出元素，`data_step` 推进源张量中保留轴的坐标，`index_step` 推进索引坐标。两个读取步长都允许为零，也可仅一个为零。
- `output_step` 用于推进输出位置。`count > 1` 时必须非零。
- 连续性为 `strided`，支持负步长和广播读取步长。调用方须为反向视图调整逻辑零点指针，并保证可访问的范围全部位于已分配的存储内。内核不接收分配大小。
- 所有指针按字节对齐即可。索引通过 `memcpy` 加载，也支持未对齐的 INT64 索引存储。
  复制数据时，scalar 使用 `memcpy`，RVV 使用按字节操作的 `spekernel::rvv::spe_memcpy`。
- 输出写入范围必须与两个输入的读取范围分离。两个只读输入可以重叠。并发调用的输出元素必须互不重叠。不支持原地 Gather。
- 调用方须保证所有位置与步长的乘积、累加后的元素偏移量和字节偏移量均可用有符号 int64 表示，且都是有效的指针偏移量。即使求和时会相互抵消，中间乘积也须符合这些条件。
- 无临时缓冲区、填充、后处理、内存分配、工作线程参数或内部线程调度。

### 参考语义

```text
reject count < 0
if count == 0: return without dereferencing any pointer
reject axis_extent <= 0 or (count > 1 and output_step == 0)
for t in [0, count):
    index = unaligned_load<Index>(indices + t * index_step * sizeof(Index))
    reject index < -axis_extent or index >= axis_extent
    if index < 0: index += axis_extent
    memcpy(output + t * output_step * element_bytes,
           data + (t * data_step + index * axis_stride) * element_bytes,
           element_bytes)
```

几何参数无效时抛出 `std::invalid_argument`。索引无效时，在计算对应数据地址之前抛出 `std::out_of_range`。
检查过程不会对索引取负，因此可以安全拒绝 `INT64_MIN`。后续元素触发异常时，先前的有效元素可能已经写入。此时调用执行失败，更新不具备原子性。
计数为零时允许传入空指针，其他几何参数均被忽略。

### 示例

```cpp
int32_t data[] = {10, 11, 12, 20, 21, 22};
int64_t index = -1;
int32_t output[3];
mlir::speir::spekernel_ext::scalar::spe_gather<4, int64_t>(
    data, &index, output, 2, 3, 1, 0, 1, 3);
// output = {20, 21, 22}
```

即使索引张量只有一个元素，调用方也可将保留轴上的这三个元素划分为独立条带。
调用方将 `data` 和 `output` 调整到各条带起点，传入该条带的 `count`，内核内部不再二次划分。
一般的多维 Gather 由外层坐标循环和这些条带表示，无需固定秩的张量描述符。

### 性能说明与已知陷阱

两种实现的 `count` 都表示元素个数。
当 `index_step == 0`、`data_step == 1` 且 `output_step == 1` 时，用经过检查的索引选取一个连续条带，一块便包含全部 `count` 个元素。
其他情况每块只包含一个元素。计数循环逐块校验索引并将其规范化，再复制 `chunk_elements * element_bytes` 字节。
RVV 在此循环内调用 `spekernel::rvv::spe_memcpy`。仍支持未对齐的字节存储。
连续字节数若超出有符号 int64 的范围，会在乘法或指针解引用前被拒绝。对于有符号步长、非连续步长和变化的索引，保留逐元素回退路径。
内核合并复制时仍须遵守参考语义中的无别名约定。未经硬件实测，不给出向量加速比或吞吐量数据。

不要传入字节步长、假定源数据稠密存储、将规范化后的 INT64 索引缩窄为 INT32，或用索引数量代表可处理的输出元素数。
索引值的边界检查无法验证调用方提供的指针或访问范围是否正确。前端对 ONNX 的接入限制可能比此公共内核 ABI 更严格。
