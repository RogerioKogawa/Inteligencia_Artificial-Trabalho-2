import pandas as pd


from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

#Hiperparaemtros
HIDDEN_LAYERS = [128, 64]
ACTIVATION = 'relu'
LEARNING_RATE = 0.001
BATCH_SIZE = 128
EPOCHS = 20



train = pd.read_csv("MNIST_dataset/mnist_train.csv")
test = pd.read_csv("MNIST_dataset/mnist_test.csv")

X_train = train.drop("label", axis=1).values
y_train = train["label"].values

X_test = test.drop("label", axis=1).values
y_test = test["label"].values



X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0


model = keras.Sequential()

#Camada de entrada(28X28)
model.add(keras.Input(shape=(784,)))

for neurons in HIDDEN_LAYERS:
    model.add(keras.layers.Dense(
        neurons,
        activation=ACTIVATION
    ))

model.add(keras.layers.Dense(10, activation='softmax'))



model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)



#treino
model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.1,
    verbose=1
)

y_pred = model.predict(X_test).argmax(axis=1)

print("\n===== RESULTADOS DO MLP =====")
print(f"Acurácia:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precisão:  {precision_score(y_test, y_pred, average='weighted') * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred, average='weighted') * 100:.2f}%")
print(f"F1-score:  {f1_score(y_test, y_pred, average='weighted') * 100:.2f}%")

print("\nMatriz de confusão:")
print(confusion_matrix(y_test, y_pred))
