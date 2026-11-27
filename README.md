<div align="center">

# 🌿 Plant Disease Classifier

**Transfer-learning CNN that diagnoses 38 crop-disease classes from a single leaf photo**

![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Model](https://img.shields.io/badge/backbone-MobileNetV2-blue)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-95.4%25-brightgreen)
![Classes](https://img.shields.io/badge/classes-38-informational)

</div>

## 📌 Problem
Crop diseases cause major yield losses, and diagnosing them usually needs an expert on site. This project builds a lightweight image classifier that identifies a plant's species and disease (or healthy state) from one leaf image. It's small enough to run on low-end mobile hardware.

## 📊 Results

| Split | Images | Accuracy | Loss |
|---|---|---|---|
| Train | 59,766 | 95.4% | – |
| Validation | 10,529 | 94.3% | – |
| **Test (held out)** | **17,572** | **95.4%** | **0.151** |

Train and test accuracy are almost the same, so the model **generalizes without overfitting**. Early stopping on validation accuracy also guards against overfitting.

<p align="center"><img src="accuracy.png" width="520" alt="Training vs validation accuracy"/></p>

### Sample predictions
<p align="center">
  <img src="pred1.png" width="240"/> <img src="pred2.png" width="240"/> <img src="pred3.png" width="240"/>
</p>

## 🧠 Approach

```
Leaf image (150×150×3)
   → MobileNetV2 (ImageNet weights, frozen)
   → Dense(512, ReLU) → Dropout(0.3) → Dense(128, ReLU)
   → Dense(38, Softmax)
```

- **Why MobileNetV2:** depthwise-separable convolutions give strong accuracy for a fraction of the compute of VGG or ResNet, which matters for on-device use in the field.
- **Augmentation:** shear, zoom, and width/height shifts (±20%) for robustness to camera angle and framing.
- **Training:** Adam optimizer and categorical cross-entropy. `EarlyStopping(patience=3)` on validation accuracy, and `ModelCheckpoint` keeps the best weights.
- **Data:** [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) on Kaggle: 87k RGB images, 14 crop species, 38 classes. 10% of the training set is held out for validation, and the dataset's separate validation folder is used as the unseen test set.

## 🗂 Repository

| File | Description |
|---|---|
| `plant_disease_prediction.ipynb` | End-to-end notebook: data pipeline, model, training, evaluation, predictions |
| `Model.h5` | Best trained model checkpoint (Keras) |
| `accuracy.png`, `pred*.png` | Training curves and sample predictions |

## ▶️ Run it

```bash
git clone https://github.com/Ashima1763/plant-disease-detection.git
cd plant-disease-detection
pip install tensorflow numpy pandas matplotlib seaborn
jupyter notebook plant_disease_prediction.ipynb
```

Inference with the saved model:

```python
from tensorflow import keras
from keras.applications.mobilenet_v2 import preprocess_input
import numpy as np

model = keras.models.load_model("Model.h5")
img = keras.utils.load_img("leaf.jpg", target_size=(150, 150))
x = preprocess_input(np.expand_dims(keras.utils.img_to_array(img), 0))
pred_class = model.predict(x).argmax()
```

## 🔭 Next steps
- Fine-tune the top MobileNetV2 blocks for a further accuracy gain
- Add a per-class confusion matrix and precision/recall, since accuracy alone hides weak classes
- Export to TensorFlow Lite and serve it behind a small FastAPI or Streamlit demo
