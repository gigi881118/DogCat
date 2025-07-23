#%%
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
import pandas as pd
import pickle
import gc
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from tensorflow.keras import mixed_precision
import argparse
import sys

# from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score,roc_auc_score,roc_curve, auc
# from tensorflow.keras.models import load_model


#%%
### 設定 GPU 記憶體增長模式 ###
# mixed_precision.set_global_policy('mixed_float16')
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ 設定 GPU 記憶體增長模式成功")
    except RuntimeError as e:
        print(f"⚠️ 設定失敗: {e}")


#%%
parser = argparse.ArgumentParser()

# 定義參數
parser.add_argument('--img_dir', type=str, default='data/train/', help='儲存所有影像的路徑(default: %(default)s)')
parser.add_argument('--batch_size', type=int, default=4, help='default: %(default)s')
parser.add_argument('--lr', type=float, default=1e-5, help='default: %(default)s')
parser.add_argument('--epochs', type=int, default=50, help='default: %(default)s')
parser.add_argument('--img_shape', type=int, nargs=2, default=[224, 224], metavar=('HEIGHT', 'WIDTH'),
                    help='(height, width), channels 固定為 3 (default: %(default)s)')

parser.add_argument('--val_batch_size', type=int, default=4, help='default: %(default)s')
parser.add_argument('--earlyStop', type=bool, default=False, help='default: %(default)s')
parser.add_argument('--patience', type=int, default=5, help='patience for early_stop (default: %(default)s)')
parser.add_argument('--model_path', type=str, default='model/model.h5', help='儲存模型的路徑 (default: %(default)s)')
parser.add_argument('--verbose', type=int, default=1, help="0 or 1 (default: %(default)s)")

args = parser.parse_args(args=[]) if 'ipykernel' in sys.argv[0] else parser.parse_args()
print(args)



# %%
# Load data
from Dataset import Dataset
train_df, val_df, test_df = Dataset("data/")

#%%
# Load Image
from ImageGenerator import CustomDataGenerator
base_dir = args.img_dir #影像存放的路徑
train_bs = args.batch_size
val_bs = args.val_batch_size
img_shape = tuple(args.img_shape + [3])  #指定影像shape

train_generator = CustomDataGenerator(train_df, directory=base_dir, batch_size=train_bs, target_size=img_shape[:2], shuffle=True)
val_generator = CustomDataGenerator(val_df, base_dir, batch_size=val_bs, target_size=img_shape[:2], shuffle=False)

# #sample a batch
# images, labels = next(iter(train_generator)) 
# print(images.shape) #image shape: (bs, 224, 224, 3)
# print(labels.shape) #image shape: (bs, )
# plt.imshow(images[0])


# %%
# Load Model
from Model import create_model
model = create_model(img_shape=img_shape)
model.summary()


#%%
# Model Compile
optimizer = tf.keras.optimizers.Adam(learning_rate=args.lr) #, weight_decay=1e-5
model.compile(optimizer = optimizer, 
              loss = 'binary_crossentropy',
              metrics=['acc']
              ) 

if args.earlyStop:
    early_stop = EarlyStopping(
        monitor='val_loss',   
        patience=args.patience,           
        restore_best_weights=True 
    )

callbacks = [early_stop] if args.earlyStop else []


# %%
history = model.fit(
    train_generator, 
    epochs=args.epochs,
    steps_per_epoch = len(train_generator),
    validation_data = val_generator,
    validation_steps= len(val_generator),
    verbose=args.verbose,
    callbacks=callbacks,
)

model.save(args.model_path)  # Save as HDF5 file
gc.collect()
tf.keras.backend.clear_session()

# Save history as a pickle file
with open(args.model_path.replace('h5', 'pkl'), 'wb') as f:
    pickle.dump(history.history, f)
print("Training history saved successfully! ✅")




