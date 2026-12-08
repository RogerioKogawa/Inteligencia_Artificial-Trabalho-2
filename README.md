# Classificação de Imagens MNIST — MLP e CNN

## Requisitos

- Python 3.12.16
- Conda (Anaconda ou Miniconda), para gerenciamento do ambiente virtual.

### Bibliotecas

| Biblioteca | Versão |
|---|---|
| TensorFlow | 2.22.0 |
| Pandas | 3.1.2 |
| Matplotlib | 3.11.2 |
| Scikit-learn | 1.9.1 |

## Instalação

Crie e ative um ambiente virtual utilizando o Conda:

```bash
conda create -n ml-tf python=3.12.16 -y
conda activate ml-tf
```

Instale as dependências:

```bash
pip install tensorflow==2.22.0 pandas==3.1.2 matplotlib==3.11.2 scikit-learn==1.9.1
```

### Download dos datasets

Os arquivos `mnist_train.csv` e `mnist_test.csv` não estão incluídos neste repositório por serem maiores que o limite de 100 MB permitido pelo GitHub.

Baixe os dois arquivos pelo Kaggle:

https://www.kaggle.com/datasets/oddrationale/mnist-in-csv?resource=download

Depois do download, coloque os arquivos dentro da pasta `MNIST_dataset`, na raiz do projeto, mantendo a seguinte estrutura:

```text
Inteligencia_Artificial-Trabalho-2/
└── MNIST_dataset/
    ├── mnist_train.csv
    └── mnist_test.csv
```

## Execução

Com o ambiente ativado, abra o terminal no diretório raiz do projeto e execute:

```bash
python main.py
```

O programa realizará o treinamento dos modelos MLP e CNN e apresentará as métricas de avaliação, gráficos comparativos, matrizes de confusão e curvas de Loss.

Link para a parte escrita: https://docs.google.com/document/d/1qS7sjzvqyRfS51sEoj8c3JM1JxVTFWtNQv9Zm30dMOE/edit?usp=sharing
