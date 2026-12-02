# 公开目标裁剪数量监督

以RGB预测目标XY/yaw、公开URDF名义相机标定及固定名义目标平面生成128×96目标裁剪。裁剪函数不读取环境GT、seed或task。语料离线单目标筛选与计数标签使用GT，训练和验证按全局seed隔离。

prepare_target_crop_corpus.py生成target-crop-count-corpus-r1：3254帧，2630训练、624验证，同时保存同尺寸全图输入用于匹配对照。没有训练模型或actor集成；视觉pilot中的原生诊断图不进入训练。

随后target-crop-count4-r2完成四组匹配训练，见src/target-crop-count-training-r2；真实6块仍误计，未接入actor。
