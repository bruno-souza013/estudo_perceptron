import numpy as np

def step_function(x):
    if x >= 0:
        return 1
    else:
        return -1

X = np.array([
    [0,0,1],
    [1,1,0]
])
y = np.array([-1,1])

#hiperparametros
taxa_aprendizado = 0.4
epochs = 50

pesos = np.array([0.4, -0.6, 0.6], dtype=float)
bias = 0.5

print("Pesos iniciais:", pesos, "Bias inicial:", bias)


for epoca in range(epochs):
    print(f"Época {epoca+1}")
    for x_i, y_i in zip(X,y):
        soma = np.dot(pesos, x_i) + bias
        y_pred = step_function(soma)
        erro = y_i - y_pred
        
        #atualização pesos e bias
        pesos += taxa_aprendizado * erro * x_i
        bias += taxa_aprendizado * erro
        
        print(f"Entrada: {x_i}, Saída prevista: {y_pred}, Erro: {erro}")
        print(f"Pesos atualizados: {pesos}, Bias atualizado: {bias}\n")
        
print("\nPesos finais:", pesos, "Bias final:", bias)

X_teste = np.array([
    [1, 1, 1],
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 1]
])

Y_teste = np.array([-1, 1, 1, -1])
print('=== Predições ===')
acertou = 0
exemplo_teste = 0

for x_i, y_i in zip(X_teste, Y_teste):
    soma = np.dot(pesos, x_i) + bias
    y_pred = step_function(soma)
    print(f"Entrada: {x_i}, Saída prevista: {y_pred}")
    erro = y_i - y_pred
    if erro == 0:
        acertou += 1
    exemplo_teste += 1
    
acuracia = acertou / exemplo_teste
print(f'Acurácia: {acuracia * 100}%')
    
        