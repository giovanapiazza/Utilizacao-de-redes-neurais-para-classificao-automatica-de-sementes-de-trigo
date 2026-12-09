# Redes neurais para classificar sementes de trigo

Trabalho desenvolvido para o Encontro de Ciência e Inovação (ENCIF). O [Encif.py](Encif.py) treina um perceptron multicamadas (MLP) para classificar amostras das variedades Kama, Rosa e Canadian. O experimento usa os sete atributos morfológicos do [Seeds Dataset da UCI](https://archive.ics.uci.edu/dataset/236/seeds).

## Modelo e treinamento

| Componente | Configuração do código |
| --- | --- |
| Entrada | Sete atributos escalados com `MinMaxScaler`. |
| Camada oculta | 10 neurônios com ativação ReLU. |
| Saída | Três neurônios com Softmax, um por classe. |
| Treinamento | RMSprop com taxa `0.001`, perda de entropia cruzada categórica e 10 mil épocas. |
| Divisão | 80% para treino e 20% para teste, com `random_state=42` na divisão. |

## Executar no Jupyter ou no Colab

1. Copie [Encif.py](Encif.py) para um notebook Python. O arquivo usa comandos iniciados por `!`, incluindo o download do dataset.
2. Execute a célula de dependências abaixo. Ao copiar o código para o notebook, pule a linha `!pip install` do arquivo, pois a célula instala também as dependências de visualização.
3. Execute o código com acesso à internet para baixar o arquivo `seeds.zip`. No Jupyter local, se `wget` ou `unzip` estiverem indisponíveis, extraia `seeds_dataset.txt` manualmente na pasta do notebook e pule os dois comandos de download e extração.

~~~python
%pip install tensorflow keras "pandas<3" numpy scikit-learn matplotlib seaborn pydot
~~~

Os scripts usam `delim_whitespace`, removido no [pandas 3.0](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html). Em uma cópia para pandas 3 ou superior, use `sep=r"\s+"` na leitura do arquivo.

A imagem da arquitetura também depende do executável `dot` do Graphviz. Os gráficos e as métricas anteriores são gerados antes dessa etapa.

## Resultados gerados

O notebook imprime acurácia, matriz de confusão e relatório de classificação. Os arquivos são salvos na pasta de trabalho do notebook.

| Arquivo | Conteúdo |
| --- | --- |
| `seeds-pairplot.pdf` | Relações entre pares de atributos, com cor por classe. |
| `mlp-class-lossfunction.png` | Entropia cruzada durante o treinamento. |
| `mlp-class-trainingaccuracy.png` | Acurácia de treinamento por época. |
| `mlp-class-confusionmatrix.png` | Matriz de confusão no conjunto de teste. |
| `model_architecture.png` | Diagrama da arquitetura da rede. |

## Limitações da avaliação

O código ajusta o `MinMaxScaler` antes da divisão, então as amostras de teste influenciam a escala usada no treino. Além disso, o relatório e a matriz recebem predições no lugar dos rótulos reais no primeiro argumento. Isso troca os eixos da matriz e afeta a interpretação da precisão e da sensibilidade por classe. Para uma avaliação independente, ajuste o escalonador apenas no treino e passe os rótulos reais antes das predições ao calcular essas métricas.
