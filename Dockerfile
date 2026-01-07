# 基础镜像
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y libgl1-mesa-glx && rm -rf /var/lib/apt/lists/*

# 1. 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. 核心步骤：把本地模型文件夹复制到镜像里的 /app/ZhengPeng7-BiRefNet
# 注意：Docker COPY 命令的第一个参数是你电脑上的文件夹名
COPY ZhengPeng7-BiRefNet ./ZhengPeng7-BiRefNet

# 3. 复制处理代码
COPY handler.py .

CMD [ "python", "-u", "handler.py" ]
