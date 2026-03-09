import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# CARREGAR DATASET

dados = fetch_california_housing()

X = pd.DataFrame(dados.data, columns=dados.feature_names)
y = dados.target

print(X.head())

# TREINO E TESTE

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODELO

modelo = LinearRegression()

modelo.fit(X_treino, y_treino)

previsoes = modelo.predict(X_teste)

# AVALIAÇÃO

erro = mean_squared_error(y_teste, previsoes)

print("Erro médio:", erro)

# GRÁFICO

plt.scatter(y_teste, previsoes)

plt.xlabel("Preço real")
plt.ylabel("Preço previsto")

plt.title("Preço real vs previsto")

plt.show()