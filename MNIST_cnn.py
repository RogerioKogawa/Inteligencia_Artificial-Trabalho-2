
import pandas as pd
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

#Hiperparametros

FILTERS_1 = 32
FILTERS_2 = 64

KERNEL_SIZE = (3, 3)
POOL_SIZE = (2, 2)

HIDDEN_NEURONS = 128
ACTIVATION = 'relu'

LEARNING_RATE = 0.001
BATCH_SIZE = 128
EPOCHS = 10

RANDOM_STATE = 42



train = pd.read_csv("MNIST_dataset/mnist_train.csv")
test = pd.read_csv("MNIST_dataset/mnist_test.csv")

X_train = train.drop("label", axis=1).values
y_train = train["label"].values

X_test = test.drop("label", axis=1).values
y_test = test["label"].values


X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Redimensionamento para o formato de imagem
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)



model = keras.Sequential()

model.add(keras.Input(shape=(28, 28, 1)))

# Primeira camada convolucional
model.add(keras.layers.Conv2D(
    FILTERS_1,
    kernel_size=KERNEL_SIZE,
    activation=ACTIVATION
))

model.add(keras.layers.MaxPooling2D(
    pool_size=POOL_SIZE
))

# Segunda camada convolucional
model.add(keras.layers.Conv2D(
    FILTERS_2,
    kernel_size=KERNEL_SIZE,
    activation=ACTIVATION
))

model.add(keras.layers.MaxPooling2D(
    pool_size=POOL_SIZE
))

# Transformação para vetor
model.add(keras.layers.Flatten())

# Camada totalmente conectada
model.add(keras.layers.Dense(
    HIDDEN_NEURONS,
    activation=ACTIVATION
))

# Camada de saída
model.add(keras.layers.Dense(
    10,
    activation='softmax'
))



model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

#Treinando

model.summary()

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)


y_pred = model.predict(X_test).argmax(axis=1)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, average='weighted'
)
recall = recall_score(
    y_test, y_pred, average='weighted'
)
f1 = f1_score(
    y_test, y_pred, average='weighted'
)

print("\n===== RESULTADOS DA CNN =====")

print(f"Acurácia:  {accuracy * 100:.2f}%")
print(f"Precisão:  {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

print("\nRelatório de classificação:")
print(classification_report(y_test, y_pred))

print("\nMatriz de confusão:")
print(confusion_matrix(y_test, y_pred))
