#%%
import tensorflow as tf
from tensorflow.keras import layers, models


# %%
def create_model(img_shape=(224, 224, 3)):
    data_augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.2),         # 對應 rotation_range=20（約 ±20% 旋轉，約等於 72°）
        layers.RandomTranslation(0.2, 0.2), # 對應 width_shift_range 和 height_shift_range
        layers.RandomZoom(0.2),             # 對應 zoom_range
        layers.RandomFlip("horizontal"),    # 對應 horizontal_flip=True
    ], name="data_augmentation")


    inputs = tf.keras.Input(shape=img_shape)
    x = data_augmentation(inputs)

    base_model=tf.keras.applications.EfficientNetB1(include_top=False, weights="imagenet",input_shape=img_shape, pooling='max') 
    x=base_model(x) 
    x = layers.BatchNormalization()(x)

    ### Combine ###
    fc1 = layers.Dense(512, activation="relu")(x)
    output_label = layers.Dense(1, activation="sigmoid", name = "label")(fc1)
    model=models.Model(inputs=inputs, outputs=output_label)

    return model
# %%
