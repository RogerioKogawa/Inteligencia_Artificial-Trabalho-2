
import matplotlib.pyplot as plt
import numpy as np

from MNIST_mlp import executar_mlp
from MNIST_cnn import executar_cnn


def gerar_grafico(resultados):

    modelos = ["MLP", "CNN"]
    metricas = ["Acurácia", "Precisão", "Recall", "F1-Score"]

    valores = np.array([
        [r["acuracia"], r["precisao"], r["recall"], r["f1"]]
        for r in resultados
    ])

    x = np.arange(len(metricas))
    largura = 0.35

    plt.figure(figsize=(9, 5))

    for i in range(len(modelos)):
        plt.bar(
            x + i * largura,
            valores[i],
            largura,
            label=modelos[i]
        )

    plt.xlabel("Métricas")
    plt.ylabel("Valor")
    plt.title("Comparação entre MLP e CNN")
    plt.xticks(x + largura / 2, metricas)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


def gerar_matrizes_confusao(resultados):

    modelos = ["MLP", "CNN"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, resultado in enumerate(resultados):

        matriz = resultado["matriz_confusao"]

        imagem = axes[i].imshow(matriz, cmap="Blues")

        axes[i].set_title(f"Matriz de Confusão - {modelos[i]}")
        axes[i].set_xlabel("Classe prevista")
        axes[i].set_ylabel("Classe real")

        axes[i].set_xticks(range(10))
        axes[i].set_yticks(range(10))

        for linha in range(10):
            for coluna in range(10):
                axes[i].text(
                    coluna, linha,
                    matriz[linha, coluna],
                    ha="center",
                    va="center",
                    color="black"
                )

        fig.colorbar(imagem, ax=axes[i])

    plt.tight_layout()
    plt.show()


def main():

    print("\n===== TREINANDO MLP =====")
    metricas_mlp = executar_mlp()

    print("\n===== TREINANDO CNN =====")
    metricas_cnn = executar_cnn()

    resultados = [metricas_mlp, metricas_cnn]

    gerar_grafico(resultados)
    gerar_matrizes_confusao(resultados)
    print("\n===== TREINANDO MLP =====")
    resultados_mlp = resultados[0]

    print("\n===== RESULTADOS MLP =====")
    print(f"Acurácia:  {resultados_mlp['acuracia'] * 100:.2f}%")
    print(f"Precisão:  {resultados_mlp['precisao'] * 100:.2f}%")
    print(f"Recall:    {resultados_mlp['recall'] * 100:.2f}%")
    print(f"F1-score:  {resultados_mlp['f1'] * 100:.2f}%")
    print(resultados_mlp['matriz_confusao'])

    print("\n===== TREINANDO CNN =====")
    resultados_cnn = resultados[1]

    print("\n===== RESULTADOS CNN =====")
    print(f"Acurácia:  {resultados_cnn['acuracia'] * 100:.2f}%")
    print(f"Precisão:  {resultados_cnn['precisao'] * 100:.2f}%")
    print(f"Recall:    {resultados_cnn['recall'] * 100:.2f}%")
    print(f"F1-score:  {resultados_cnn['f1'] * 100:.2f}%")
    print(resultados_cnn['matriz_confusao'])


if __name__ == "__main__":
    main()
