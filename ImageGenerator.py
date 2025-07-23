# %%
import numpy as np
import tensorflow as tf
import pandas as pd
import io
import contextlib
from tensorflow.keras.preprocessing.image import ImageDataGenerator



# %%
class CustomDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, dataframe, directory, batch_size=32, target_size=(224, 224), shuffle=False):
        self.dataframe = dataframe
        self.directory = directory
        self.batch_size = batch_size
        self.target_size = target_size 
        self.shuffle = shuffle

        # Rescale 圖片
        self.datagen = ImageDataGenerator(rescale=1./255) 
        self.on_epoch_end()  # 確保索引初始化

    def __len__(self):
        return int(np.ceil(len(self.dataframe) / self.batch_size))
    
    def on_epoch_end(self):
        self.indexes = np.arange(len(self.dataframe))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        silent_output = io.StringIO()

        # 取得 batch
        indexes = self.indexes[index * self.batch_size : (index + 1) * self.batch_size]
        batch_data = self.dataframe.iloc[indexes]

        # 產生圖片數據的生成器
        with contextlib.redirect_stdout(silent_output):
            self.image_generator = self.datagen.flow_from_dataframe(
                dataframe=batch_data,
                directory=self.directory, 
                x_col="im_name",
                y_col="label",  
                target_size=self.target_size,
                batch_size=self.batch_size,
                class_mode="raw",  # 讓標籤保持數字格式
                shuffle=False, 
                color_mode='rgb',  # Forces images to have 3 channels
            )

        # 取出圖片與標籤
        images, labels = next(self.image_generator)
        X_batch = images 
        y_batch = np.array(labels)
    
        return X_batch, y_batch