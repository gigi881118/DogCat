# Dog vs Cat Classifier 

This project uses **EfficientNetB1** and **data augmentation** techniques to classify images of dogs and cats {dog=1, cat=0} using TensorFlow/Keras.

## 🌟 Augmentation
* `layers.RandomRotation(0.2)` <br>
  → Randomly rotates the image by ±20% (approximately ±72°)

* `layers.RandomTranslation(0.2, 0.2)` <br>
  → Randomly shifts the image horizontally and vertically by 20%

* `layers.RandomZoom(0.2)` <br>
  → Randomly zooms in/out by up to 20%

* `layers.RandomFlip("horizontal")` <br>
  → Randomly flips the image horizontally


## 📁 Project Structure
```
DogCat/ <br>
├── Run.py                      # Training script
├── Dataset.py                  # Load train,val,test csv
├── Model.py                    # Model Structure
├── ImageGenerator.py        
├── toolkit/                 
    ├── Train_Test_Split.py     # Saved train,val,test csv at data/
├── model/                      # Saved models and histories
├── Evaluate_Result/            # Saved evaluate result from Evaluate.py
├── data/                       
    ├── train/                  # images
    ├── train_df.csv  
    ├── val_df.csv 
    ├── test_df.csv  
├── requirements.txt               
├── README.md   # This file
├── Dockerfile  # Setup Tensorflow Enviroment
```


## 🚀 How to Run

1. Build Docker image and run 
   ```bash
   docker build -t dogcats .

   docker run -it --gpus all -v .:"/app" dogcats
   ```
   <!-- Install requirements: -->
<!-- 
   ```bash
   pip install -r requirements.txt
   ``` -->
<br>

2. Train Test Split
   ```bash
   python toolkit/Train_Test_Split.py
   ```

    This step splits the data into training,  validation and testing sets, and generates a corresponding CSV file in the following format:

    |  im_name        | label |  ID      |
    |-----------------|-------|----------|
    |dog.10247.jpg    | 1     | 10247    |
    |cat.916.jpg      | 0     | 916      |
    |cat.4948.jpg     | 0     | 4948     |

<br>

3. Model Training
   ```bash
   python Run.py   --img_dir 'data/train/'
                   --batch_size 32
                   --lr 1e-05
                   --epochs 50
                   --img_shape 224 224
                   --val_batch_size 200
                   --earlyStop False
                   --patience 5
                   --model_path 'model/model.h5'
                   --verbose 1
   ```
<br>

4. Model Evaluation
   ```bash
   python Evaluate.py   --evaluate_df 'test'
                        --img_dir 'data/train/'
                        --save_img_dir 'Evaluate_Result/'
                        --batch_size 8
                        --model_path 'model/model.h5'
                        --history True
                        --img_shape 224 224
   ```