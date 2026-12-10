# COLMAP + Metric3D 默认流程

默认路线：COLMAP → Metric3D → 2D-SuGaR → FA融合 → SuGaR精化。
双击打开控制台.cmd。照片建议10~30张，同一相机、同一静态对象、视角重叠，工作路径使用英文。
Metric3D使用本地E:/Metric3D源码和Metric3D-weights中的giant2权重，每张图可能耗时约一分钟。使用去畸变相机实际内参。
原始分辨率图片较大时训练可能显存不足，可先对照片统一缩小再新建COLMAP场景，不能改已生成场景图片。
VGGT_可删除归档可以整体删除；不要删除2d-sugar、Metric3D、Metric3D-weights、FA_HDTSDF最新版或Miniforge共享环境。
已有旧VGGT先验场景不可当作新Metric3D场景复用，请用新运行名称。
纹理网格导出与FA锐边分支仍关闭，本次没有重新完整训练。

本包通过settings.py读取config.json或config.example.json。启动console.py后打开127.0.0.1:8765。Metric3D源码当前固定E:/Metric3D。新电脑仍需配置依赖与扩展。第三方许可证不变。
