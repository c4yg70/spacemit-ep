# OKF Kernel 条目模板

复制以下骨架描述一个 kernel 或一个特化家族。字段名称保持稳定，便于
`okf-helper` 和其他文档工具检索。

```markdown
### spe_xxxx
- 状态（Status）：`stable` | `experimental` | `deprecated` | `unverified`
- Scope：`spekernel` | `spekernel_ext`
- 证据：声明、实现、注册/调度信息是否一致
- 语义分类：unary | binary | nn | cv | layout | utility

#### 架构（Arch）
- 按架构列出显式特化：`template void spe_xxxx<...>(...);`
- 命名空间、向量宽度或 IME 要求：`...`
- 调度与 fallback：`...`

#### 模板参数（Template）
- `T`：含义、允许的数据类型、已注册取值。
- `mb` / `nb` / `kb`：分块含义和已注册取值。
- 几何或操作枚举参数：含义和允许取值。
- epilogue 或布尔参数：含义和已注册组合。

#### 接口（API）
```cpp
// 精确声明，包括 offset、stride 和运行时参数。
```
- 输入和输出：形状、布局、所有权和 alias 关系。
- stride 与 offset 单位：字节或元素，逐维说明。
- 连续性：`contiguous`、`strided` 或 `restricted`，并说明依据。
- 对齐与有效范围：数据类型对齐、尾块和边界行为。
- scratch、pad、config、epilogue 指针：是否允许为空以及数据结构。

#### 参考语义（ref）
```text
// 用简短伪代码说明计算语义和边界行为。
```

#### 示例（example）
```cpp
// 最小可用调用或调度示例。
```
说明如何选择特化，以及结果和布局是什么。

#### 性能说明（Performance notes）
- 只写有 benchmark 依据的数字或有实现依据的定性结论。

#### 已知陷阱（Known pitfalls）
- 失败模式、ABI 陷阱、不支持的组合和 fallback 注意事项。

#### 证据
- 声明、实现、注册/调度信息已完成交叉核对。
```

## 字段语义

`状态` 针对具体模板参数组合。`架构` 必须同时说明命名空间和 CPU 特性要求。
`模板参数` 描述编译期选择；运行时形状和 stride 必须放在 `接口` 中。

`接口` 是调用方约束。如果实现只接受 `stride == sizeof(T)`，或者内部使用
`ptr[i]`，就必须标为 `restricted`，不能因为签名带 stride 就宣称支持任意
非连续视图。

`参考语义` 描述“做什么”，`示例` 描述“怎么调用”，`证据` 只描述核对结果，
不展开工程内部实现位置。
