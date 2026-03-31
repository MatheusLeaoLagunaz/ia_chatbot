import pandas as pd

# ====== 1. Ler os arquivos ======
train = pd.read_csv("healthcare-chatbot/Data/Training.csv")
test = pd.read_csv("healthcare-chatbot/Data/Testing.csv")

# ====== 2. Quantidade de registros ======
qtd_train = len(train)
qtd_test = len(test)
total = qtd_train + qtd_test

# ====== 3. Percentuais ======
percent_train = (qtd_train / total) * 100
percent_test = (qtd_test / total) * 100

# ====== 4. Exibir resultados ======
print("===== RESULTADO =====")
print(f"Total de registros: {total}")
print(f"Treino: {qtd_train} registros ({percent_train:.2f}%)")
print(f"Teste: {qtd_test} registros ({percent_test:.2f}%)")

