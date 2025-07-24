FROM tensorflow/tensorflow:2.10.1-gpu
    
COPY requirements.txt requirements.txt
RUN pip install -r requirements.txt
# 建立工作目錄
WORKDIR /app
