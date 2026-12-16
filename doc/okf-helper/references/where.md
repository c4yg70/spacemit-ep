# Where 分块内核

## spe_where_1d

| 字段 | 内容 |
| --- | --- |
| 状态 | `stable`，显式实例 |
| 作用域 | `spekernel_ext` |
| 语义分类 | 逐元素选择 |
| 证据 | 公共声明、scalar 和 RVV 实例与 artifact 选择结果一致 |

### 架构

当架构支持 RVV 且目标包声明具备该能力时，`SelectSpeWhere1dNs` 返回 RVV 命名空间，否则返回 scalar 命名空间。
scalar 和 RVV 均实例化 `ElementBytes` 为 1、2、4、8 的组合。选择器拒绝其他宽度。

### 接口

```cpp
namespace mlir::speir::spekernel_ext::scalar {
template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void * x,
                  const void * y,
                  void * output,
                  int64_t count,
                  bool condition_broadcast,
                  bool x_broadcast,
                  bool y_broadcast);
}
```

RVV 命名空间提供相同的声明。每个指针都指向对应块的逻辑起点。`count` 是输出元素个数。`condition` 的每个元素占一个字节，非零时选择 `x`，为零时选择 `y`。内核按位复制选中的元素。

输出连续。每个输入都可以独立选择连续存储或广播。广播标志为真时，整个块都取该输入的第零个元素，元素步长为零。标志为假时，步长为一。
调用方须保证访问范围有效、`count * ElementBytes` 可用 `int64_t` 表示，并将两个数据输入和输出都按 `ElementBytes` 对齐。
计数为非正数时允许使用空指针。

当元素位置相同且宽度一致时，输入和输出可以共用存储。若输入元素要广播到更大的输出，其存储必须与输出分离。调用方负责将输出划分为互不重叠的区间。内核无需临时缓冲区。

### 参考语义

```text
for i in [0, count):
    if condition[0 if condition_broadcast else i] != 0:
        output[i] = copy_bytes(x[0 if x_broadcast else i], ElementBytes)
    else:
        output[i] = copy_bytes(y[0 if y_broadcast else i], ElementBytes)
```

### 示例

下例使用字节掩码，将 16 位 `x` 广播到连续存储的 16 位 `y` 的范围。scalar 实例逐一选择 `count` 个输出元素。

```cpp
mlir::speir::spekernel_ext::scalar::spe_where_1d<2>(
    mask, x, y, output, count, false, true, false);
```

### 性能说明

条件通过广播提供时，整个块只选择一个输入。内核批量复制选中的连续输入，或用选中的单个值填充整块。条件逐元素变化时，RVV 按向量通道选择，每个输出向量只写回一次。
Default 在调用内核前，根据张量步长和广播形状推导相容的连续块。
