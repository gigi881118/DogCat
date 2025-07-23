#%%
import os
import pandas as pd


#%%
def Dataset(data_dir):
    train_df = pd.read_csv(os.path.join(data_dir, "train_df.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val_df.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test_df.csv"))
    return train_df, val_df, test_df



