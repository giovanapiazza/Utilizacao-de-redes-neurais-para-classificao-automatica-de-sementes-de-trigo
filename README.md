# Classificacao de Sementes com Redes Neurais Artificiais (MLP)

Este projeto foi desenvolvido para apresentacao no ENCIF (Encontro de Ciencia e Inovacao). O trabalho explora o uso de Redes Neurais Artificiais (Multi-Layer Perceptron) para a identificacao automatica de tres variedades de sementes de trigo, utilizando a biblioteca TensorFlow/Keras.

## Descricao do Projeto

O objetivo deste estudo e avaliar o desempenho de uma rede neural profunda na tarefa de classificacao de graos. Diferente de metodos estatisticos tradicionais, o modelo busca aprender relacoes nao-lineares entre as caracteristicas morfologicas das sementes para maximizar a acuracia da predicao.

### Etapas Principais:
- Processamento de Dados: Carregamento do dataset UCI e normalizacao das variaveis utilizando MinMaxScaler para otimizar o treinamento da rede.
- Analise Exploratoria: Geracao de Pairplots para visualizar a distribuicao das classes e a correlacao entre atributos.
- Arquitetura da Rede Neural: Implementacao de uma rede sequencial com camadas densas, utilizacao da funcao de ativacao ReLU em camadas ocultas e Softmax na camada de saida.
- Treinamento: Execucao de ciclos de treinamento (epochs) com monitoramento da perda (Categorical Crossentropy) e acuracia.
- Validacao: Teste do modelo com dados nao vistos e geracao de metricas de desempenho.

## Tecnologias Utilizadas

- Linguagem: Python
- Framework de Deep Learning: TensorFlow e Keras
- Manipulacao e Visualizacao de Dados: Pandas, NumPy, Matplotlib e Seaborn
- Pre-processamento e Metricas: Scikit-Learn

## Arquitetura do Modelo

A rede neural foi configurada com:
1. Camada de Entrada: Correspondente ao numero de atributos do dataset.
2. Camada Oculta: 10 neuronios com ativacao ReLU.
3. Camada de Saida: 3 neuronios (representando as variedades Kama, Rosa e Canadian) com ativacao Softmax.
4. Otimizador: RMSprop com taxa de aprendizado de 0.001.

## Resultados e Metricas

O sistema gera automaticamente graficos de desempenho para analise academica:
- Grafico de Entropia Cruzada: Evolucao do erro durante o treinamento.
- Grafico de Acuracia: Evolucao da taxa de acerto por epoca.
- Matriz de Confusao: Visualizacao detalhada de acertos e erros por classe (Rosa, Kama e Canadense).
- Relatorio de Classificacao: Metricas de precisao, recall e f1-score.

## Como Executar

1. Clone este repositorio.
2. Instale as dependencias necessarias:
   pip install tensorflow numpy pandas scikit-learn matplotlib seaborn
3. Execute o script. O codigo realiza o download do conjunto de dados automaticamente, treina o modelo e salva as imagens dos resultados no diretorio local.

---
Trabalho apresentado no ENCIF - Encontro de Ciencia e Inovacao.
