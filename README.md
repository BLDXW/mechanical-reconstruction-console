# COLMAP + Metric3D 默认流程

默认路线：COLMAP → Metric3D → 2D-SuGaR → FA融合 → SuGaR精化。
双击打开控制台.cmd。照片建议10~30张，同一相机、同一静态对象、视角重叠，工作路径使用英文。
Metric3D使用本地E:/Metric3D源码和Metric3D-weights中的giant2权重，每张图可能耗时约一分钟。使用去畸变相机实际内参。
原始分辨率图片较大时训练可能显存不足，可先对照片统一缩小再新建COLMAP场景，不能改已生成场景图片。
VGGT_可删除归档可以整体删除；不要删除2d-sugar、Metric3D、Metric3D-weights、FA_HDTSDF最新版或Miniforge共享环境。
已有旧VGGT先验场景不可当作新Metric3D场景复用，请用新运行名称。
纹理网格导出与FA锐边分支仍关闭，本次没有重新完整训练。

本包通过settings.py读取config.json或config.example.json。启动console.py后打开127.0.0.1:8765。Metric3D源码当前固定E:/Metric3D。新电脑仍需配置依赖与扩展。第三方许可证不变。

## FA-HDTSDF 特征点超限修复

在控制台目录执行 `python apply_vcm_budget.py E:/FA_HDTSDF_v0.3_rim`，请将路径换成实际包含 `fa_hdtsdf` 的源码目录。OG-CAD 内置版可指定 `OG-CAD/vendor/FA_HDTSDF_v0.2`。补丁仅适用于校验一致的源码，保留原文件为 `pipeline.py.before-vcm`。请在 geometry 环境运行 `python -c "import fa_hdtsdf; print(fa_hdtsdf.__file__)"` 确认导入位置。

VCM 采样超过默认 12000 个点时将像素步长加倍后重试，保留所有视角。采样变稀可能影响细节，比较实验请记录日志中的最终步长。已通过合成测试，尚未验证完整 DTU scan55 流程。

## Metric3D 离线权重

从 [Metric3D 模型仓库](https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_giant2_800k.pth) 下载到配置的 source_root 下的 `Metric3D-weights/metric_depth_vit_giant2_800k.pth`。使用前核对模型许可和 SHA-256 值 `22d64c4dec098fa56eb17b6f22b1fb7d16b4742c66a9c8ee73e7dae61c0d2a1b`。默认 COLMAP 流程无需 VGGT 的 model.pt。
