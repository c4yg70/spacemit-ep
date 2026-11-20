# OCR 审查规则

项目规则保存在 [rule.json](rule.json)，以 [AGENTS.md](../AGENTS.md) 和
[CONTRIBUTING.md](../CONTRIBUTING.md) 为准。所有审查意见使用中文。

## 匹配顺序

OCR 对每个文件只采用首个匹配的项目规则，不会累加后续匹配项。
文档规则优先于模块目录规则，其余规则从具体路径排到通用路径，兜底规则放在最后。

| 顺序 | 路径 | 检查内容 |
| --- | --- | --- |
| 1 | 文档路径，见下文 | 隐私脱敏、路径与步骤可迁移性、说明与实现一致、验证证据 |
| 2 | `src/spine_kernel_ext/**` | 内核契约、注册与构建、内存和数值安全、RVV/IME 汇编、文档与验证、注释约定 |
| 3 | `src/paddle/**` | 上游约定与负责人标记例外、注释约定 |
| 4 | `**/*.{c,cc,cpp,cxx,h,hh,hpp,hxx,inl,h.in,hpp.in}` | C/C++ 的 TODO/FIXME/HACK 标记及设计注释保护 |
| 5 | `**/*` | 其他文件的通用审查要求 |

每条规则都包含中文输出、证据、验证范围和路径可移植性等通用要求。
内核、Paddle 和 C/C++ 规则还包含相关的注释要求；这是为了适配首条匹配机制，更新通用要求时须同步各条规则。
`merge_system_rule: true` 仅合并 OCR 对应文件类型的内置规则，不会继承其他项目路径规则；
内置建议仍须结合项目的 ABI、上游约定和架构实现判断。

内核专项依据见 [kernel-ext-dev](../.agents/skills/kernel-ext-dev/SKILL.md)、
[OKF 索引](../doc/okf-helper/references/INDEX.md) 和
[构建与验证流程](../.agents/skills/build-verify/SKILL.md)。按实际变更应用检查，
不为纯格式或文档修改要求无关运行测试。

## 文档隐私与可迁移性

文档匹配范围包括所有 `.md`、`.markdown`、`.mdx`、`.rst`、`.adoc`、`.asciidoc`、
`.html`、`.htm` 文件，任意层级的 `doc/`、`docs/` 目录，以及无扩展名或 `.txt` 结尾的
`README`、`CHANGELOG`、`CONTRIBUTING`、`INSTALL`、`BUILD`、`USAGE`、`MIGRATION` 文件。
普通构建和依赖清单不因扩展名为 `.txt` 就归入文档规则。
文档路径使用单层花括号枚举完整 glob，不嵌套花括号；修改后须用 `ocr rules check` 验证每类匹配，
避免 OCR 未完整展开模式时漏审部分文档。

工程文档严禁包含真实个人姓名、个人账号与联系方式、具体 IP、内部主机/域名及凭据等私密信息。
正文、代码块、表格、链接、日志、截图和附件同样适用；审查意见也不得再次复制泄露值。
产品名称、公共 API 和代码标识符按技术含义判断。

仓库文件使用相对引用。外部工具链、SDK、模型、构建和部署位置使用参数、环境变量或运行时发现，
例如 `${TOOLCHAIN_ROOT}`、`${MODEL_PATH}`、`${DEPLOY_DIR}`，并说明其含义、来源及替换方法。
不得写入开发机绝对路径、个人目录、具体挂载/网络共享位置或 file URI；
文档不沿用源码规则中共享基础设施具体路径的例外。

操作步骤须说明工作目录、工具与版本、架构与依赖前提、变量定义、资源准备和输出位置，
使读者更换机器或账号后仍能按相同步骤执行。
内核和 Paddle 目录内的文档也优先命中文档规则；其中内核文档仍须核对接口、注册和 OKF 契约。

## 修改后检查

在仓库根目录执行 `ocr rules check <repo-relative-path>` 查看最终命中的规则。
至少检查五层各一个文件，并检查模块目录内的文档，确认专项要求、中文输出及适用的注释约定同时生效。
例如：

```bash
ocr rules check CONTRIBUTING.md
ocr rules check src/spine_kernel_ext/src/ime2/README.md
ocr rules check src/spine_kernel_ext/src/ime2/spe_kernel_ext_mv.cc
ocr rules check src/paddle/CMakeLists.txt
ocr rules check src/utils/utils.h
ocr rules check CMakeLists.txt
```

路径匹配检查不调用 LLM，也不代表已经完成代码审查。另需检查 JSON 语法并运行适用 hooks：

```bash
python3 -m json.tool .opencodereview/rule.json > /dev/null
pre-commit run --files .opencodereview/rule.json .opencodereview/README.md
```
