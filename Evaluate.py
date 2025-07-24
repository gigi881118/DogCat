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
import seaborn as sns
from tensorflow.keras.callbacks import EarlyStopping
import io
import contextlib
import IPython
from tensorflow.keras import mixed_precision
import argparse
import sys
from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score, classification_report, confusion_matrix, accuracy_score,roc_auc_score,roc_curve, auc
from datetime import datetime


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
parser.add_argument('--evaluate_df', type=str, default='test', help='train or val or test(default: %(default)s)')
parser.add_argument('--img_dir', type=str, default='data/train/', help='儲存所有影像的路徑(default: %(default)s)')
parser.add_argument('--save_img_dir', type=str, default='Evaluate_Result/', help='將執行過程中產生的圖檔儲存至指定路徑(default: %(default)s)')
parser.add_argument('--batch_size', type=int, default=8, help='default: %(default)s')
parser.add_argument('--model_path', type=str, default='model/model.h5', help='儲存模型的路徑 (default: %(default)s)')
parser.add_argument('--history', type=bool, default=True, help='Show history plot or not  (default: %(default)s)')
parser.add_argument('--img_shape', type=int, nargs=2, default=[224, 224], metavar=('HEIGHT', 'WIDTH'),
                    help='(height, width), channels 固定為 3, 若是 load_model 失敗則須指定 img_shape (default: %(default)s)')
args = parser.parse_args(args=[]) if 'ipykernel' in sys.argv[0] else parser.parse_args()

print(args)


# %%
# Load Model

model = None

try:
    model = load_model(args.model_path)
    print("Load Successfully")
    img_shape = model.input_shape[1:]
except Exception as e:
    print(f"load_model 讀取失敗，請改用 load_weights")
    print("Trying to load weights from:", args.model_path)

if model == None:
    try:
        from Model import create_model
        img_shape = tuple(args.img_shape + [3])  #指定影像shape
        model = create_model(img_shape = img_shape)
        model.load_weights(args.model_path)
        print("Load Successfully")
    except Exception as e:
        print(f"讀取失敗, error: {e}")
else:
    print("無法成功載入模型，系統將結束程式執行")
    exit() 



# %%
# Load data
from Dataset import Dataset
train_df, val_df, test_df = Dataset("data/")

if args.evaluate_df == "test":
    data = test_df
elif args.evaluate_df == "val":
    data = val_df
else: 
    data = train_df

#%%
# Load Image
from ImageGenerator import CustomDataGenerator
base_dir = args.img_dir #影像存放的路徑
test_bs = args.batch_size
test_generator = CustomDataGenerator(data, base_dir, batch_size=test_bs, target_size=img_shape[:2], shuffle=False)

# #sample a batch
# images, labels = next(iter(test_generator)) 
# print(images.shape) #image shape: (bs, 224, 224, 3)
# print(labels.shape) #image shape: (bs, )
# plt.imshow(images[0])

#%%
## Create folder for saving images
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
save_path = args.save_img_dir + timestamp
if not os.path.exists(save_path):
    os.makedirs(save_path)


#%%
# # 繪製訓練期間之 loss 曲線 /  Acc 曲線
if args.history:
    fname = args.model_path.replace("h5", "pkl")
    with open(fname, 'rb') as f:
        history0 = pickle.load(f)

    # 繪製 loss 曲線
    plt.plot(history0['loss'], marker='o', linestyle='-', color='blue', label='Train Loss')   # 藍色圓點實線
    plt.plot(history0['val_loss'], marker='o', linestyle='-', color='red', label='Validation Loss')  # 紅色方塊虛線
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    savename = save_path + "/loss_plot.jpg"
    plt.savefig(savename, dpi=300, bbox_inches='tight')  
    # plt.show()
    plt.close()


    # 繪製 Acc 曲線
    plt.plot(history0['acc'], marker='o', linestyle='-', color='blue', label='Train ACC')   # 藍色圓點實線
    plt.plot(history0['val_acc'], marker='o', linestyle='--', color='red', label='Validation ACC')  # 紅色方塊虛線
    plt.xlabel('Epochs')
    plt.ylabel('ACC')
    plt.title('Training and Validation ACC')
    plt.legend()
    plt.grid(True)
    savename = save_path + "/acc_plot.jpg"
    plt.savefig(savename, dpi=300, bbox_inches='tight')  
    # plt.show()
    plt.close()


#%%
### Prediction ###
y_pred_scores = model.predict(test_generator, steps = len(test_generator))
gc.collect()
tf.keras.backend.clear_session()

### Classification Report ###
y_test = data['label']
y_pred = (y_pred_scores > 0.5).astype("int32")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))
gc.collect()
tf.keras.backend.clear_session()

acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 3))
ax.axis('off')
text = f"Accuracy: {acc:.4f}\n\nClassification Report:\n{report}"
ax.text(0.01, 0.99, text, verticalalignment='top', fontsize=12, fontfamily='monospace')
savename = save_path + "/classification_report.jpg"
plt.savefig(savename, dpi=300, bbox_inches='tight')  
# plt.show()
plt.close()

### Confusion Matrix ###
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Class 0', 'Class 1'], yticklabels=['Class 0', 'Class 1'])
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.title('Confusion Matrix')
savename = save_path + "/CM.jpg"
plt.savefig(savename, dpi=300, bbox_inches='tight')  
# plt.show()
plt.close()


# Compute ROC curve and AUC
fpr, tpr, _ = roc_curve(y_test, y_pred_scores)
auc_score = roc_auc_score(y_test, y_pred_scores)
print(f'AUC = {auc_score:.2f}')

roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')  # Diagonal reference line
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.grid()
savename = save_path + "/ROC_Curve.jpg"
plt.savefig(savename, dpi=300, bbox_inches='tight')  
# plt.show()
plt.close()


