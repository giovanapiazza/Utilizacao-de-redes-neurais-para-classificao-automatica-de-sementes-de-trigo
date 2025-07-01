# Baixar e descompactar o conjunto de dados
!wget -c https://archive.ics.uci.edu/static/public/236/seeds.zip
!unzip -u seeds.zip

# Importar e inspecionar o conjunto de dados
!pip install tensorflow numpy pandas scikit-learn
import tensorflow as tf
import numpy as np
import pandas as pd
import keras # Biblioteca de Redes Neurais
from keras import layers # Camadas para uma rede neural
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, ConfusionMatrixDisplay
from tensorflow.keras.utils import plot_model # Print the network
import matplotlib.pyplot as plt # Biblioteca de Gráficos
from sklearn.model_selection import train_test_split

# Ler o arquivo de dados e adicionar os nomes das colunas
data = pd.read_csv('seeds_dataset.txt', delim_whitespace=True, header=None)
data.columns = ['Área', 'Perímetro', 'Compacidade', 'Comprimento do Grão', 'Largura do Grão',
                'Coeficiente de Assimetria', 'Comprimento do Sulco do Grão', 'Classe'] # A última coluna é a classe
data.head()  # Exibir as primeiras 5 amostras

# Visualizando o conjunto de dados
import seaborn as sns
import matplotlib.pyplot as plt

# Criar um gráfico de pares para visualizar as relações entre as variáveis
sns.pairplot(data, hue='Classe', markers=["o", "s", "D"])
plt.savefig("seeds-pairplot.pdf")

# Kama=Rosa
# Rosa=Bege
# Canadense=Roxo

# Visualizando as primeiras linhas do dataset
print(data.head())

# Embaralhar apenas as linhas
data_shuffled = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Verificar as primeiras linhas embaralhadas
print(data_shuffled.head())


# Separar características e classes
X = data.iloc[:, :-1]  # Todas as colunas exceto a última
y = data.iloc[:, -1]   # Última coluna como rótulos

# Normalizando os dados
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Binário para as classes (usando as classes como números)
y_binarized = label_binarize(y, classes=[1, 2, 3])  # Usando números reais das classes do dataset

# Criando o conjunto de dados de treinamento e teste
from sklearn.model_selection import train_test_split
train_x, test_x, train_y, test_y = train_test_split(X_scaled, y_binarized, test_size=0.2, random_state=42)

# Verificando as dimensões do conjunto de dados
print('As dimensões do conjunto de dados de treinamento (entradas) são: ', train_x.shape)
print('As dimensões do conjunto de dados de treinamento (saídas) são: ', train_y.shape)
print('As dimensões do conjunto de dados de teste (entradas) são: ', test_x.shape)
print('As dimensões do conjunto de dados de teste (saídas) são: ', test_y.shape)

# Função para definir a arquitetura do modelo
def build_model():
    # Definindo a arquitetura
    model = keras.Sequential([
        layers.Input(shape=[len(train_x.columns)]),
        layers.Dense(10, activation="relu"),
        layers.Dense(3, activation="softmax")  # 3 classes de saída
    ])

    # Definindo o otimizador
    optimizer = keras.optimizers.RMSprop(learning_rate=0.001)

    # Compilando o modelo
    model.compile(loss='categorical_crossentropy',
                  optimizer=optimizer,
                  metrics=['categorical_crossentropy', 'accuracy'])

    return model

model = build_model()
model.summary()

# Treinamento do modelo
EPOCHS = 10000

history = model.fit(
    train_x, train_y, epochs=EPOCHS, verbose=1
)

# Gráficos de perda e acurácia
plt.plot(history.history['categorical_crossentropy'])
plt.title('Entropia Cruzada Categórica de Treinamento')
plt.ylabel('Entropia Cruzada Categórica')
plt.xlabel('Época')
plt.legend(['Erro'], loc='upper right')
plt.savefig("mlp-class-lossfunction.png")
plt.show()

plt.plot(history.history['accuracy'])
plt.title('Acurácia de Treinamento')
plt.ylabel('Acurácia')
plt.xlabel('Época')
plt.legend(['Acurácia'], loc='lower right')
plt.savefig("mlp-class-trainingaccuracy.png")
plt.show()

# Avaliação do modelo
test_predictions = model.predict(test_x)
print(confusion_matrix(test_predictions.argmax(axis=1), test_y.argmax(axis=1)))
print(classification_report(test_predictions.argmax(axis=1), test_y.argmax(axis=1), target_names=['Rosa', 'Kama', 'Canadense']))
print('A acurácia no conjunto de teste é igual a: %.4f ' % accuracy_score(test_predictions.argmax(axis=1), test_y.argmax(axis=1)))

# Matriz de confusão
cm = confusion_matrix(test_predictions.argmax(axis=1), test_y.argmax(axis=1))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Rosa', 'Kama', 'Canadense'])
disp.plot(cmap="bwr")
plt.title('Matriz de Confusão para o Conjunto de Teste')
plt.savefig("mlp-class-confusionmatrix.png")
plt.show()

# Salvar a arquitetura do modelo como uma imagem
plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)
