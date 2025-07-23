#%%
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

#%%
if __name__ == "__main__": 
    dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(dir)
    #### 創造一個 dataset，儲存 label, im_name, ID 等資訊 ###
    data_dir = '../data/train/'
    data_list = os.listdir(data_dir)
    print(f'length of dataset: {len(data_list)}')


    #%%
    data = pd.DataFrame({"im_name": data_list})
    label, ID, _ = zip(*[im_name.split('.') for im_name in data['im_name']])
    data['label'] = label
    data['ID'] = ID

    # 對標籤編碼:　dog=1, cat=0
    data['label'] = data['label'].map({"dog": 1, "cat": 0})
    data.head(5)


    # %%
    # Train Test Split
    # (80% train, 10% validation, 10% test)
    train_df, temp_df = train_test_split(data, test_size=0.2, random_state=42) # random_state=42
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42) # random_state=42

    # Train size: 20000, Validation size: 2500, Test size: 2500
    print(f"Train size: {len(train_df)}, Validation size: {len(val_df)}, Test size: {len(test_df)}")

    # Label 分布
    print("train: \n", train_df['label'].value_counts(), "\n")
    print("val: \n", val_df['label'].value_counts(), "\n")
    print("test: \n", test_df['label'].value_counts())


    # %%
    train_df.to_csv('../data/train_df.csv', index = False)
    print("Saved as data/train_df.csv Successfully")

    val_df.to_csv('../data/val_df.csv', index = False)
    print("Saved as data/val_df.csv Successfully")

    test_df.to_csv('../data/test_df.csv', index = False)
    print("Saved as data/test_df.csv Successfully")


