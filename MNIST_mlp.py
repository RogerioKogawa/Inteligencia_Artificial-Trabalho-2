
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def executar_mlp(pasta_base="MNIST_dataset"):

    # Hiperparâmetros
    HIDDEN_LAYERS = [128, 64]
    ACTIVATION = 'relu'
    LEARNING_RATE = 0.001
    BATCH_SIZE = 200
    EPOCHS = 20

    # Carregamento
    train = pd.read_csv(f"{pasta_base}/mnist_train.csv")
    test = pd.read_csv(f"{pasta_base}/mnist_test.csv")

    X_train = train.drop("label", axis=1).values
    y_train = train["label"].values

    X_test = test.drop("label", axis=1).values
    y_test = test["label"].values

    # Normalização
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # Construção do modelo
    model = keras.Sequential()
    model.add(keras.Input(shape=(784,)))

    for neurons in HIDDEN_LAYERS:
        model.add(keras.layers.Dense(
            neurons,
            activation=ACTIVATION
        ))

    model.add(keras.layers.Dense(10, activation='softmax'))

    # Compilação
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Treinamento
    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        verbose=1
    )

    # Curva de Loss
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history['loss'],
        label='Treinamento'
    )

    plt.plot(
        history.history['val_loss'],
        label='Validação'
    )

    plt.title('Curva de Loss - MLP')
    plt.xlabel('Épocas')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

    # Previsões
    y_pred = model.predict(X_test).argmax(axis=1)

    # Métricas
    resultados = {
        "acuracia": accuracy_score(y_test, y_pred),
        "precisao": precision_score(
            y_test, y_pred, average='weighted'
        ),
        "recall": recall_score(
            y_test, y_pred, average='weighted'
        ),
        "f1": f1_score(
            y_test, y_pred, average='weighted'
        ),
        "matriz_confusao": confusion_matrix(y_test, y_pred)
    }
    
    return resultados
