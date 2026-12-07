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


def executar_cnn(pasta_base="MNIST_dataset"):

    # Hiperparâmetros
    FILTERS_1 = 32
    FILTERS_2 = 64

    KERNEL_SIZE = (3, 3)
    POOL_SIZE = (2, 2)

    HIDDEN_NEURONS = 128
    ACTIVATION = 'relu'

    LEARNING_RATE = 0.001
    BATCH_SIZE = 400
    EPOCHS = 10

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

    # Redimensionamento para o formato de imagem
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    # Construção do modelo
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

    # Compilação
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Resumo do modelo
    model.summary()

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

    plt.title('Curva de Loss - CNN')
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
