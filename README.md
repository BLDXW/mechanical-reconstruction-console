# Mechanical Reconstruction Console

Windows 本地机械零件多视图重建工作台：VGGT → 先验适配 → 2D-SuGaR → FA-HDTSDF → 网格精化。

## 当前可用范围

本项目是已配置研究环境的控制台与适配器，不含完整第三方软件发行版。
已在 RTX 4050 Laptop 6GB、Windows 11 上完成两视图224像素、2次训练和2次精化的接口冒烟测试。FA测试关闭特征分支，精化关闭纹理导出。测试只证明调用链可运行，不证明精度或模型完整性。

## 本机直接启动

1. 解压项目；复制 `config.example.json` 为 `config.json`。默认路径对应开发时已安装的本机环境，若未移动依赖可直接使用。
2. 用任何 Python 3.10+ 启动控制台（服务本身只用标准库）：
   ```powershell
   & E:\Miniforge3\envs\geometry\python.exe .\console.py
   ```
3. 浏览器打开 http://127.0.0.1:8765/ 。关闭运行服务的终端可停止服务；请先等训练完成，不要在训练中关闭。
4. 填照片目录（2～4张）、英文工作目录和新运行名称。一键运行会执行真实推理与训练。
5. 查看逐阶段日志及FA质量报告。每次保存parameters.json；重新实验请换运行名称。

`launch.cmd` 是可选入口，要求系统已安装 Windows Python Launcher (`py`)；否则使用上面的命令。

## 另一台电脑需要配置

`config.json` 的 `source_root` 必须包含：
- `vggt-main/`：facebookresearch/vggt 源码。
- `VGGT-1B-model.pt`：官方研究权重，另行下载并遵守其许可证。
- `2d-sugar/`：作者源码，递归取得子模块，版本记录在 `upstream.json`。
- `FA_HDTSDF_v0.3_rim/`：用户提供的最新dot更新源码；禁止自动替换为旧包。

`environment_root` 下需要3个环境：
- `sugar/python.exe`：Python 3.9、torch 2.0.1+cu118、torchvision 0.15.2+cu118、numpy 1.26.4、PyTorch3D 0.7.4、nvdiffrast 0.4.0；编译作者所需diff-surfel-rasterization、diff-gaussian-rasterization、simple-knn；安装Open3D 0.18、kornia、mediapy、scikit-learn、lpips、scipy、PyMCubes、fvcore、iopath、rich、trimesh、plyfile等。
- `surfel/python.exe`：VGGT推理环境，本机使用torch 2.0.1+cu118的兼容冒烟测试配置，包含einops、huggingface_hub、Pillow、numpy、scipy；不是VGGT官方固定环境复现。
- `geometry/python.exe`：Python 3.10，安装用户最新FA包及其依赖。

编译工具：CUDA Toolkit 11.8、MSVC 14.34、Windows SDK。本项目不自动安装驱动、编译器或绕过管理员确认。
国内Python依赖可优先清华镜像；CUDA版PyTorch按官方对应版本下载。第三方安装细节以各作者仓库为准。

## 应用必要兼容修改

先确认2d-sugar版本与 `upstream.json` 一致。对干净源码执行：
```powershell
git -C "你的2d-sugar目录" apply --check "本项目绝对路径/compatibility.patch"
git -C "你的2d-sugar目录" apply "本项目绝对路径/compatibility.patch"
```
本机原目录已经应用这些修改，不要重复应用。补丁包括无效深度过滤、安全归一化、先验法向损失掩码和设备一致性。补丁校验失败时停止，勿强制覆盖。

## 操作步骤

页面的一键任务依次执行：环境检查、VGGT场景、VGGT先验、2D训练、渲染FA输入、FA融合、颜色传递、SuGaR精化。
默认224像素、2次迭代是接口测试；增加迭代不等于保证质量。照片必须是同一静止对象、有重叠视图。
输出：scene/、model/、frames/、fa/report.json、fa/hybrid.ply、fa/colored.ply、refined/下的.pt。
当前终点是精化检查点，不是已验证纹理网格导出。

## 研究边界

VGGT深度转法向并非独立Metric3D法向；单视图种子观测不是SfM多视图匹配。没有真实尺度，不能将体素值理解为毫米。置信度是有效性掩码，不是校准概率。
FA默认feature-mode none、最多3000 blocks。锐边分支、完整训练收敛、实际尺寸精度、最终纹理输出仍需实验。
只监听127.0.0.1；不要通过端口转发公开控制台。不要并发启动多个GPU任务。日志与输出不上传云端。

## 上传GitHub

只上传本项目文件。不要上传config.json、权重、照片、环境、训练结果或无授权的第三方代码。仓库可先设为私有。
```powershell
git init
git add .
git commit -m "Add local reconstruction console and adapters"
```
之后在GitHub创建空仓库，再按其提示添加remote和push。本包未自动创建仓库或推送。

## 许可证

本项目未替用户决定原创代码的开源许可证；公开发布前由作者/权利人选择。`compatibility.patch` 包含第三方代码上下文，须遵守2D-SuGaR及其上游许可证。不得将所有依赖统一宣称为MIT。
官方来源与许可证：
- https://github.com/prajwalcr/2d-sugar
- https://github.com/facebookresearch/vggt
- https://github.com/hbb1/2d-gaussian-splatting
- https://github.com/Anttwo/SuGaR
- https://github.com/facebookresearch/pytorch3d
- https://github.com/NVlabs/nvdiffrast
- FA-HDTSDF：以用户最新源包的授权为准。

