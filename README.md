
# Transfer Learning com MobileNetV2 - Cats vs Dogs 🐶🐱

Este projeto aplica Transfer Learning com a arquitetura MobileNetV2 para classificar imagens de gatos e cachorros usando o dataset público **Cats vs Dogs**.

---

## 📦 Dataset
- Fonte: [Google ML Datasets](https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip)
- Contém:
  - 2.000 imagens para treino
  - 1.000 imagens para validação

---


## ⚙️ Requisitos
- Python 3.8+
- TensorFlow 2.x
- Google Colab (recomendado)

---
## 🧰 Bibliotecas Utilizadas
```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import os
import zipfile
```

---

## 📥 Etapas do Projeto

### 1. Download e Extração do Dataset
```python
import os
import zipfile
import tensorflow as tf

# Baixar o dataset
url = 'https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip'
zip_path = tf.keras.utils.get_file('cats_and_dogs_filtered.zip', origin=url)

# Extrair manualmente
extract_path = os.path.join(os.path.dirname(zip_path), 'cats_and_dogs_filtered')
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(os.path.dirname(zip_path))

# Definir os diretórios
base_dir = extract_path
train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')

# Verificar se os diretórios existem
print("Base:", base_dir)
print("Existe train_dir?", os.path.exists(train_dir))
print("Existe validation_dir?", os.path.exists(validation_dir))
```
Resultado:
```
Base: /root/.keras/datasets/cats_and_dogs_filtered
Existe train_dir? True
Existe validation_dir? True
```

### 2. Pré-processamento das Imagens
```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    validation_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)
```
Resultado:
```
Found 2000 images belonging to 2 classes.
Found 1000 images belonging to 2 classes.
```

### 4. Construção do Modelo com MobileNetV2
```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Congela a base

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

```
Resultado:
```
Downloading data from https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5
9406464/9406464 ━━━━━━━━━━━━━━━━━━━━ 0s 0us/step
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ mobilenetv2_1.00_224            │ (None, 7, 7, 1280)     │     2,257,984 │
│ (Functional)                    │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ global_average_pooling2d        │ (None, 1280)           │             0 │
│ (GlobalAveragePooling2D)        │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 1)              │         1,281 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 2,259,265 (8.62 MB)
 Trainable params: 1,281 (5.00 KB)
 Non-trainable params: 2,257,984 (8.61 MB)
```

### 5. Treinamento
```python
history = model.fit(train_generator, validation_data=val_generator, epochs=5)
```
Resultado:
```
/usr/local/lib/python3.12/dist-packages/keras/src/trainers/data_adapters/py_dataset_adapter.py:121: UserWarning: Your `PyDataset` class should call `super().__init__(**kwargs)` in its constructor. `**kwargs` can include `workers`, `use_multiprocessing`, `max_queue_size`. Do not pass these arguments to `fit()`, as they will be ignored.
  self._warn_if_super_not_called()
Epoch 1/5
63/63 ━━━━━━━━━━━━━━━━━━━━ 136s 2s/step - accuracy: 0.8614 - loss: 0.3457 - val_accuracy: 0.9750 - val_loss: 0.0939
Epoch 2/5
63/63 ━━━━━━━━━━━━━━━━━━━━ 128s 2s/step - accuracy: 0.9699 - loss: 0.0965 - val_accuracy: 0.9820 - val_loss: 0.0745
Epoch 3/5
63/63 ━━━━━━━━━━━━━━━━━━━━ 128s 2s/step - accuracy: 0.9788 - loss: 0.0632 - val_accuracy: 0.9850 - val_loss: 0.0633
Epoch 4/5
63/63 ━━━━━━━━━━━━━━━━━━━━ 181s 3s/step - accuracy: 0.9813 - loss: 0.0555 - val_accuracy: 0.9850 - val_loss: 0.0588
Epoch 5/5
63/63 ━━━━━━━━━━━━━━━━━━━━ 129s 2s/step - accuracy: 0.9883 - loss: 0.0423 - val_accuracy: 0.9840 - val_loss: 0.0551
```


### 6. Avaliação
```python
loss, accuracy = model.evaluate(val_generator)
print(f"Acurácia na validação: {accuracy:.2f}")
```

**Resultado:**
```
32/32 ━━━━━━━━━━━━━━━━━━━━ 42s 1s/step - accuracy: 0.9861 - loss: 0.0477
Acurácia na validação: 0.98
```

---

## 📈 Gráficos de Desempenho
```python
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Treino')
plt.plot(history.history['val_accuracy'], label='Validação')
plt.legend()
plt.title('Acurácia')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Treino')
plt.plot(history.history['val_loss'], label='Validação')
plt.legend()
plt.title('Loss')
plt.show()
```
Resultado:
![Resultado_treino](images/teste_transfer_learning_acuracia.png)
---

## 📎 Upload da imagem para Predição
```
from google.colab import files
uploaded = files.upload()
```
![Dica de uso:](images/escolher_arquivo.png)
Resultado:
```
gato1.jfif
gato1.jfif(image/jpeg) - 391486 bytes, last modified: 20/09/2025 - 100% done
Saving gato1.jfif to gato1.jfif
```


## 🔍 Predição com Imagem Enviada
```python
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt

# Pega o nome do arquivo enviado pelo upload
img_path = list(uploaded.keys())[0]

# Carregar e redimensionar para 224x224 (mesmo tamanho do modelo)
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img) / 255.0  # normalizar
img_array = np.expand_dims(img_array, axis=0)  # adicionar batch dimension

# Fazer predição
prediction = model.predict(img_array)

# Mostrar imagem
plt.imshow(image.load_img(img_path))  
plt.axis("off")

# Exibir resultado
if prediction[0][0] > 0.5:
    plt.title(f"Classe prevista: 🐶 Cachorro ({prediction[0][0]:.2f})")
else:
    plt.title(f"Classe prevista: 🐱 Gato ({1 - prediction[0][0]:.2f})")

plt.show()


**Resultado:**
```
## 🖼️ Exemplos de Predição

### Cachorro
![Classe prevista: Cachorro](images/classe_prevista_cachorro.png)

### Gato
![Classe prevista: Gato](images/classe_prevista_gato.png)

### Imagem original enviada - Gato
![Gato](images/gato1.jfif)

### Imagem original enviada - Cachorro
![Cachorro](images/dog1.png)
