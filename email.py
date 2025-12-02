import numpy as np
import pandas as pd

dados = pd.read_csv("email.csv")
X = dados.iloc[:,:-1].values
y = dados["y"].values



def step_function(x):
    if x >= 0:
        return 1
    else:
        return -1

taxa_aprendizado = 0.1
epochs = 50

# atribuindo pesos e biais inicias
pesos = np.random.rand(X.shape[1])
bias = np.random.rand(1)[0]

print(f"Pesos iniciais: {pesos} - Bias inicias: {bias}")

# treinamento
for epoca in range(epochs):
    print(f"Época {epoca+1}")
    for x_i, y_i in zip(X,y):
        soma = np.dot(pesos, x_i) + bias
        y_pred = step_function(soma)
        erro = y_i - y_pred
        # atualizando pesos e bias
        pesos += taxa_aprendizado * erro * x_i
        bias += taxa_aprendizado * erro
        print(f"Entrada: {x_i}, Saída previsada: {y_pred}, Erro: {erro}")
        
X_teste = np.array([
    [8, 1, 1, 18],   
    [0, 0, 0, 0],    
    [3, 1, 0,  5],   
    [1, 0, 1,  1],   
])
Y_Teste = np.array([1, -1, 1, -1])

print('=== Predição ===')
acertou = 0
exemplo_teste = 0

for x_i, y_i in zip(X_teste, Y_Teste):
    soma = np.dot(pesos, x_i) + bias
    y_pred = step_function(soma)
    print(f"Entrada: {x_i}, Saída prevista: {y_pred}")
    erro = y_i - y_pred
    if erro == 0:
        acertou += 1
    exemplo_teste += 1
acuracia = (acertou / exemplo_teste) * 100
print(f'Acurácia: {acuracia}%')
