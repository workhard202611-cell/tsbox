# GitHub 协作

根据 [GitHub 的 README 展示顺序](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-readmes)，管理目录的 README 会优先于根目录出现。此处使用 GUIDE.md 保留根目录的项目介绍，索引和源码同样由目录测试检查。

[项目首页](../README.md) · [贡献指南](../CONTRIBUTING.md)

| 文件或目录 | 用途 |
| --- | --- |
| [`pull_request_template.md`](pull_request_template.md) | 创建 Pull Request 时提示作者交代目标、复现方法、兼容性和数据检查。 |
| [`workflows/`](workflows/README.md) | 主分支与 Pull Request 的代码和测试检查。 |

工作流使用只读仓库权限，测试只依赖合成输入与临时文件。变更需要的本机权重或真实数据不应添加到流水线。
