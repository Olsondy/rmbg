# verify_local.py
import torch
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F
import os
import time

# 1. 检查模型路径
LOCAL_MODEL_PATH = "./ZhengPeng7-BiRefNet"
print(f"--> 正在检查模型路径: {LOCAL_MODEL_PATH}")
if not os.path.exists(LOCAL_MODEL_PATH):
    print("❌ 错误: 找不到模型文件夹！请检查目录结构。")
    exit(1)

# 2. 尝试加载模型
print("--> 正在加载模型 (这可能需要几秒钟)...")
try:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 如果是 Intel Mac 且没装 CUDA 驱动，通常会回退到 CPU，这对于测试没问题
    print(f"--> 运行设备: {device}")
    
    model = AutoModelForImageSegmentation.from_pretrained(
        LOCAL_MODEL_PATH, 
        trust_remote_code=True,
        local_files_only=True
    )
    model.to(device)
    model.eval()
    print("✅ 模型加载成功！文件是完整的。")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    exit(1)

# 3. 模拟一次推理 (可选)
# 你可以在文件夹里放一张叫 test.jpg 的图来测试
test_image_path = "test.png"
if os.path.exists(test_image_path):
    print(f"--> 发现 {test_image_path}，正在进行推理测试...")
    try:
        # 简单模拟 handler.py 中的预处理
        img = Image.open(test_image_path).convert("RGB")
        w, h = img.size
        
        # 预处理 (保持比例 + Padding)
        transform_normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        target_size = 1024
        scale = target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img_resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        img_tensor = transforms.ToTensor()(img_resized)
        img_tensor = transform_normalize(img_tensor)
        pad_w = target_size - new_w
        pad_h = target_size - new_h
        img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), value=0)
        input_tensor = img_tensor.unsqueeze(0).to(device)

        # 推理
        start_time = time.time()
        with torch.no_grad():
            preds = model(input_tensor)[-1].sigmoid().cpu()
        print(f"✅ 推理完成，耗时: {time.time() - start_time:.2f}s")
        
        # 保存结果看一眼
        pred = preds[0][0]
        pred = pred[:new_h, :new_w] # 去除 padding
        pred_pil = transforms.ToPILImage()(pred).resize((w, h), Image.Resampling.BILINEAR)
        
        # 保存 mask (可选,用于调试)
        pred_pil.save("test_result_mask.png")
        print("✅ Mask 已保存为 test_result_mask.png")
        
        # 关键步骤:将 mask 应用到原图,生成透明背景的抠图结果
        result_image = img.copy()
        result_image.putalpha(pred_pil)  # 将 mask 作为 alpha 通道
        result_image.save("test_result_final.png")
        print("✅ 最终抠图结果已保存为 test_result_final.png (透明背景)")
        print("   👉 这才是真正的背景去除效果！")
        
    except Exception as e:
        print(f"❌ 推理过程报错: {e}")
        import traceback
        traceback.print_exc()
else:
    print("ℹ️ 没有找到 test.jpg，跳过推理测试。(只要模型加载成功，通常就没问题)")
