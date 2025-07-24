FROM tensorflow/tensorflow:2.10.1-gpu

# 安裝 Python 3.9.23（選用，或用 image 內建版本即可）
RUN apt-get update && \
    apt-get install -y python3.9 python3.9-distutils && \
    ln -sf python3.9 /usr/bin/python3
    
COPY requirements.txt requirements.txt
RUN pip install -r requirements.txt
# 選擇性：建立工作目錄
WORKDIR /app
