# **Lab de Visualización: Embedding + Deep Learning**
Autor: *Tu Nombre Aquí*  
Fecha: 2025-09-25  

Este notebook presenta una exploración y visualización de embeddings y modelos deep learning, incluyendo análisis, gráficos y conclusiones.
---



```python
import pandas as pd
```


```python
df=pd.read_csv("c:/Users/basti/OneDrive/Escritorio/csv_estudio_datascience/twitter_training.csv")
df_copia=df.copy()
#Renombrar las columas
df_copia=df_copia.rename(columns={"2401":"Tweet_Id","Borderlands":"Entity","Positive":"Sentiment","im getting on borderlands and i will murder you all ,":"Text"})

#quitar espacios y dejar en minusculas para luego codificar las variables
df_copia['Sentiment'] = df_copia['Sentiment'].str.strip().str.lower()
#Normalizar la columna sentiment
sentiment_map = {
    "negative":0,
    "positive":1,
    "neutral":2,
    "irrelevant":3
}
df_copia['Sentiment'] = df_copia['Sentiment'].replace(sentiment_map)

#Limpieza de la columna texto, quitando espacios
df_copia['Text'] = df_copia['Text'].str.replace(r'([.,!?()])', r'\1', regex=True)
df_copia['Text'] = df_copia['Text'].str.replace(r'\s{2,}', ' ', regex=True)
df_copia['Text'] = df_copia['Text'].str.lower()
df_copia['Text'] = df_copia['Text'].str.strip()
df_copia

```

    C:\Users\basti\AppData\Local\Temp\ipykernel_32584\1817848557.py:15: FutureWarning: Downcasting behavior in `replace` is deprecated and will be removed in a future version. To retain the old behavior, explicitly call `result.infer_objects(copy=False)`. To opt-in to the future behavior, set `pd.set_option('future.no_silent_downcasting', True)`
      df_copia['Sentiment'] = df_copia['Sentiment'].replace(sentiment_map)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Tweet_Id</th>
      <th>Entity</th>
      <th>Sentiment</th>
      <th>Text</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2401</td>
      <td>Borderlands</td>
      <td>1</td>
      <td>i am coming to the borders and i will kill you...</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2401</td>
      <td>Borderlands</td>
      <td>1</td>
      <td>im getting on borderlands and i will kill you ...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2401</td>
      <td>Borderlands</td>
      <td>1</td>
      <td>im coming on borderlands and i will murder you...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2401</td>
      <td>Borderlands</td>
      <td>1</td>
      <td>im getting on borderlands 2 and i will murder ...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2401</td>
      <td>Borderlands</td>
      <td>1</td>
      <td>im getting into borderlands and i can murder y...</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>74676</th>
      <td>9200</td>
      <td>Nvidia</td>
      <td>1</td>
      <td>just realized that the windows partition of my...</td>
    </tr>
    <tr>
      <th>74677</th>
      <td>9200</td>
      <td>Nvidia</td>
      <td>1</td>
      <td>just realized that my mac window partition is ...</td>
    </tr>
    <tr>
      <th>74678</th>
      <td>9200</td>
      <td>Nvidia</td>
      <td>1</td>
      <td>just realized the windows partition of my mac ...</td>
    </tr>
    <tr>
      <th>74679</th>
      <td>9200</td>
      <td>Nvidia</td>
      <td>1</td>
      <td>just realized between the windows partition of...</td>
    </tr>
    <tr>
      <th>74680</th>
      <td>9200</td>
      <td>Nvidia</td>
      <td>1</td>
      <td>just like the windows partition of my mac is l...</td>
    </tr>
  </tbody>
</table>
<p>74681 rows × 4 columns</p>
</div>




```python
df_copia.isnull().sum()
df_copia = df_copia.dropna(subset=['Text'])
df_copia.isnull().sum()
```




    Tweet_Id     0
    Entity       0
    Sentiment    0
    Text         0
    dtype: int64




```python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Parámetros
max_words = 10000   # cantidad máxima de palabras en el vocabulario
max_len = 50        # longitud máxima de cada tweet (palabras)

# 1. Crear el tokenizador
tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")

# 2. Ajustar el tokenizador a nuestros textos
tokenizer.fit_on_texts(df_copia['Text'])

# 3. Convertir los textos en secuencias numéricas
X_seq = tokenizer.texts_to_sequences(df_copia['Text'])

# 4. Aplicar padding para que todas tengan la misma longitud
X_pad = pad_sequences(X_seq, maxlen=max_len, padding='post', truncating='post')

# 5. Guardar también las etiquetas (y)
y = df_copia['Sentiment'].values

print("Ejemplo de texto original:", df_copia['Text'].iloc[0])
print("Convertido en secuencia:", X_seq[0][:10])  # mostramos primeras 10 palabras
print("Después de padding:", X_pad[0])

```

    Ejemplo de texto original: i am coming to the borders and i will kill you all,
    Convertido en secuencia: [3, 121, 405, 4, 2, 6744, 5, 3, 53, 435]
    Después de padding: [   3  121  405    4    2 6744    5    3   53  435   13   28    0    0
        0    0    0    0    0    0    0    0    0    0    0    0    0    0
        0    0    0    0    0    0    0    0    0    0    0    0    0    0
        0    0    0    0    0    0    0    0]



```python
# Verificar el tipo de datos de 'y' debido a que tuve problemas porque a pesar de pasarla codificacion numero seguian como tipo object
print(y.dtype)

df_copia['Sentiment'] = df_copia['Sentiment'].astype(int)

print(y.dtype)  # Debe ser int64

```

    int64
    int64


    C:\Users\basti\AppData\Local\Temp\ipykernel_32584\3504346948.py:4: SettingWithCopyWarning: 
    A value is trying to be set on a copy of a slice from a DataFrame.
    Try using .loc[row_indexer,col_indexer] = value instead
    
    See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
      df_copia['Sentiment'] = df_copia['Sentiment'].astype(int)



```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

embedding_dim = 50

model = Sequential()
model.add(Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_len))
model.add(LSTM(64))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(4, activation='softmax'))  # 4 clases: negative, positive, neutral, irrelevant

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

```

    c:\Users\basti\AppData\Local\Programs\Python\Python313\Lib\site-packages\keras\src\layers\core\embedding.py:97: UserWarning: Argument `input_length` is deprecated. Just remove it.
      warnings.warn(



```python
history = model.fit(X_pad, y, epochs=10, batch_size=32, validation_split=0.2)

```

    Epoch 1/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m55s[0m 28ms/step - accuracy: 0.2914 - loss: 1.3721 - val_accuracy: 0.2764 - val_loss: 1.3498
    Epoch 2/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m53s[0m 29ms/step - accuracy: 0.3857 - loss: 1.3128 - val_accuracy: 0.3891 - val_loss: 1.3354
    Epoch 3/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m50s[0m 27ms/step - accuracy: 0.5310 - loss: 1.1076 - val_accuracy: 0.5012 - val_loss: 1.2423
    Epoch 4/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m63s[0m 34ms/step - accuracy: 0.7096 - loss: 0.7585 - val_accuracy: 0.4737 - val_loss: 1.5474
    Epoch 5/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m68s[0m 27ms/step - accuracy: 0.8000 - loss: 0.5567 - val_accuracy: 0.4757 - val_loss: 1.8237
    Epoch 6/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m52s[0m 28ms/step - accuracy: 0.8499 - loss: 0.4289 - val_accuracy: 0.4775 - val_loss: 2.2493
    Epoch 7/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m41s[0m 22ms/step - accuracy: 0.8780 - loss: 0.3456 - val_accuracy: 0.4646 - val_loss: 2.7836
    Epoch 8/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m44s[0m 24ms/step - accuracy: 0.8985 - loss: 0.2836 - val_accuracy: 0.4630 - val_loss: 2.9631
    Epoch 9/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m48s[0m 26ms/step - accuracy: 0.9113 - loss: 0.2480 - val_accuracy: 0.4545 - val_loss: 3.2128
    Epoch 10/10
    [1m1850/1850[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m52s[0m 28ms/step - accuracy: 0.9202 - loss: 0.2181 - val_accuracy: 0.4554 - val_loss: 3.5678



```python
# Evaluar el modelo en el conjunto de datos de entrenamiento
train_loss, train_acc = model.evaluate(X_pad, y)
print(f'Pérdida en entrenamiento: {train_loss}')
print(f'Precisión en entrenamiento: {train_acc}')

```

    [1m2313/2313[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m21s[0m 9ms/step - accuracy: 0.8399 - loss: 0.8449
    Pérdida en entrenamiento: 0.8449044227600098
    Precisión en entrenamiento: 0.8398540616035461



```python
import numpy as np
# Nueva frase para predecir
new_text = ["I like nvida!"]

# Preprocesar la nueva frase
new_text_seq = tokenizer.texts_to_sequences(new_text)
new_text_pad = pad_sequences(new_text_seq, maxlen=max_len, padding='post', truncating='post')

# Realizar la predicción
pred = model.predict(new_text_pad)
pred_class = np.argmax(pred, axis=1)
pred_class=int(pred_class)
class_names = {0: "negative", 1: "positive", 2: "neutral", 3: "irrelevant"}
print(f"Sentimiento predicho:{class_names[pred_class]}")


```

    [1m1/1[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 226ms/step
    Sentimiento predicho:positive


    C:\Users\basti\AppData\Local\Temp\ipykernel_32584\4108181506.py:12: DeprecationWarning: Conversion of an array with ndim > 0 to a scalar is deprecated, and will error in future. Ensure you extract a single element from your array before performing this operation. (Deprecated NumPy 1.25.)
      pred_class=int(pred_class)

