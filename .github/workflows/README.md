# 持续集成

[GitHub 协作](../GUIDE.md) · [测试地图](../../tests/README.md)

[`ci.yml`](ci.yml) 在提交到 `main` 和打开或更新 Pull Request 时运行。任务只有读取代码的权限。

1. 在 Ubuntu 上准备 Python 3.11 与 CPU 版 PyTorch，安装 `.[full,dev]`。
2. 校验依赖、Ruff 规范、文件说明、相对链接和源码目录。
3. 使用合成数据运行单元与集成测试。TimesFM 使用替身对象核对输入输出，不读取真实权重。
4. 构建源代码分发包和 wheel，验证能否打包。工作流不发布到包索引。

遇到失败先查看具体步骤的日志，然后在根目录按 [测试说明](../../tests/README.md) 重现。更新第三方 Action 时核实官方版本和固定提交。
