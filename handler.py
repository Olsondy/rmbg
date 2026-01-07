import runpod
import torch
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from PIL import Image
import io
import base64
import os
import torch.nn.functional as F

# --- 1. 配置与加载 ---
LOCAL_MODEL_PATH = "./ZhengPeng7-BiRefNet" 
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Loading Model from: {LOCAL_MODEL_PATH}...")
if not os.path.exists(LOCAL_MODEL_PATH):
    raise FileNotFoundError(f"Path not found: {LOCAL_MODEL_PATH}")

# 加载模型
model = AutoModelForImageSegmentation.from_pretrained(
    LOCAL_MODEL_PATH, 
    trust_remote_code=True,
    local_files_only=True
)
model.to(device)
model.eval()
print("Model Loaded Successfully.")

# 标准化参数 (BiRefNet 官方参数)
transform_normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# --- 2. 核心辅助函数：图像预处理 (带填充) ---
def preprocess_image(image):
    """
    将图片调整为 1024x1024，但保持长宽比（使用 Padding 填充），
    防止图像变形导致分割精度下降。
    """
    w, h = image.size
    target_size = 1024

    # 1. 计算缩放比例，保持长边为 1024
    scale = target_size / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # 2. 缩放图片
    image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # 3. 转换为 Tensor 并归一化
    image_tensor = transforms.ToTensor()(image)
    image_tensor = transform_normalize(image_tensor)

    # 4. Padding (填充到 1024x1024)
    # F.pad 参数顺序: (左, 右, 上, 下)
    # 我们只需要填充右边和下边（因为左上角对齐即可，简单有效）
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    
    # 这里的 pad 值用 0 (黑色) 即可，因为经过 Normalize 后背景会有数值，模型能适应
    image_tensor = F.pad(image_tensor, (0, pad_w, 0, pad_h), value=0)
    
    return image_tensor.unsqueeze(0), (new_w, new_h)

# --- 3. 核心处理函数 ---
def process_image(job):
    job_input = job["input"]
    image_data = job_input.get("image")
    
    if not image_data:
        return {"error": "No image provided"}

    try:
        # 1. 读取图片
        image_bytes = base64.b64decode(image_data)
        original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        original_size = original_image.size # (W, H)

        # 2. 智能预处理 (含 Padding)
        input_tensor, valid_size = preprocess_image(original_image)
        input_tensor = input_tensor.to(device)

        # 3. 推理
        with torch.no_grad():
            # BiRefNet 输出通常是 list/tuple，取最后一个作为最终结果
            preds = model(input_tensor)[-1].sigmoid().cpu()

        # 4. 后处理：去除 Padding
        # preds shape: [1, 1, 1024, 1024]
        pred = preds[0][0] # shape: [1024, 1024]
        
        # 只取有效区域 (去除刚才填充的黑边)
        valid_w, valid_h = valid_size
        pred = pred[:valid_h, :valid_w]

        # 5. 还原回原图尺寸
        pred_pil = transforms.ToPILImage()(pred)
        mask = pred_pil.resize(original_size, Image.Resampling.BILINEAR)

        # 6. 合成 (抠图)
        # 复制原图，将 Mask 放入 Alpha 通道
        result_image = original_image.copy()
        result_image.putalpha(mask)

        # 7. 导出
        buffered = io.BytesIO()
        result_image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return {"output_image": img_str}

    except Exception as e:
        import traceback
        traceback.print_exc() # 在 RunPod 日志中打印报错，方便调试
        return {"error": str(e)}

runpod.serverless.start({"handler": process_image})
