import numpy as np
import matplotlib.pyplot as plt

# Questão A: Modelo de regressão linear múltipla

dados = np.genfromtxt(
    "arsenio_dataset (1).csv",
    delimiter=",",
    skip_header=1,
)

x_idade = dados[:, 0]
x_beber = dados[:, 2]
x_cozinhar = dados[:, 3]
x_agua = dados[:, 4]
y = dados[:, 5]

X = np.column_stack((np.ones(len(x_idade)), x_idade, x_beber, x_cozinhar, x_agua))

B = np.linalg.inv(X.T @ X) @ (X.T @ y)

# Questão B: Modelo para prever arsênio nas unhas

previsao = np.array([1, 30, 5, 5, 0.135])
y_pred = previsao @ B
print("Arsênio nas unhas usando predefinições:")
print(f"{y_pred:.4f}\n")

# Questão D: Valor do R score

soma_total = np.sum((y - y.mean()) ** 2)
soma_residuos = np.sum((y - (X @ B)) ** 2)
r2 = 1 - soma_residuos / soma_total
print("R score:")
print(f"{r2:.4f}")

# Questão E: Valor do R score ajustado

p = X.shape[1] - 1  # numero de preditores

r2_ajustado = 1 - (1 - r2) * (len(y) - 1) / (len(y) - p - 1)

print("R score ajustado:")
print(f"{r2_ajustado:.4f}\n")

# Questão F: Modelo só com arsenio na agua como preditor

X_arsenio_agua = np.column_stack((np.ones(len(x_agua)), x_agua))
B_arsenio_agua = np.linalg.inv(X_arsenio_agua.T @ X_arsenio_agua) @ (
    X_arsenio_agua.T @ y
)

y_pred_arsenio_agua = X_arsenio_agua @ B_arsenio_agua

# R score do modelo de arsenio na agua
soma_total_arsenio_agua = np.sum((y - y.mean()) ** 2)
soma_residuos_arsenio_agua = np.sum((y - y_pred_arsenio_agua) ** 2)
r2_arsenio_agua = 1 - soma_residuos_arsenio_agua / soma_total_arsenio_agua

print("R score do modelo de arsenio na agua:")
print(f"{r2_arsenio_agua:.4f}")

# R score ajustado do modelo de arsenio na agua
p_arsenio_agua = X_arsenio_agua.shape[1] - 1
r2_ajustado_arsenio_agua = 1 - (1 - r2_arsenio_agua) * (len(y) - 1) / (
    len(y) - p_arsenio_agua - 1
)

print("R score ajustado do modelo de arsenio na agua:")
print(f"{r2_ajustado_arsenio_agua:.4f}\n")

# Questão A1, B1 e C1: Tabela de valores ajustados para todas as observações de y e Residuos

y_ajustado = X @ B
residuos = y - y_ajustado
obs = np.arange(1, len(y) + 1)

tabela = np.column_stack((obs, y, y_ajustado, residuos))
tabela_formatada = []
for linha in tabela:
    obs_int = int(linha[0])
    valores = [f"{v:.1f}" for v in linha[1:]]
    tabela_formatada.append([obs_int] + valores)

fig, ax = plt.subplots(figsize=(8, 6))
ax.axis("tight")
ax.axis("off")
colunas = ["Observação", "Valor observado Yi", "Valor ajustado ŷi", "Resíduo ei"]
table = ax.table(cellText=tabela_formatada, colLabels=colunas, loc="center")
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.2)
plt.title("Valores observados, ajustados e resíduos", fontsize=12)
# plt.savefig("tabela_residuos.png", bbox_inches="tight") # Salvar imagem da tabela
# plt.show() # Mostra a tabela


# Questão G: Modelo com intercepto forçado a zero

X_zero = np.column_stack((x_idade, x_beber, x_cozinhar, x_agua))
B_zero = np.linalg.inv(X_zero.T @ X_zero) @ (X_zero.T @ y)
y_pred_zero = X_zero @ B_zero

# R score sem intercepto
soma_total_zero = np.sum((y - y.mean()) ** 2)
soma_residuos_zero = np.sum((y - y_pred_zero) ** 2)
r2_zero = 1 - soma_residuos_zero / soma_total_zero

# RMSE sem intercepto
rmse_zero = np.sqrt(np.mean((y - y_pred_zero) ** 2))
print("R score do modelo com intercepto forçado a zero:")
print(f"{r2_zero:.4f}")

print("RMSE do modelo com intercepto forçado a zero:")
print(f"{rmse_zero:.4f}\n")

# Questão H: Calculo do RMSE e MAE do modelo completo e do modelo só de arsenio na água

# RMSE
rmse = np.sqrt(np.mean((y - (X @ B)) ** 2))
rmse_arsenio_agua = np.sqrt(np.mean((y - y_pred_arsenio_agua) ** 2))


# MAE
mae = np.mean(np.abs(y - (X @ B)))
mae_arsenio_agua = np.mean(np.abs(y - y_pred_arsenio_agua))

print("RMSE do modelo completo: ")
print(f"{rmse:.4f}")
print("MAE do modelo completo: ")
print(f"{mae:.4f}\n")
print("RMSE do modelo de arsenio na agua: ")
print(f"{rmse_arsenio_agua:.4f}")
print("MAE do modelo de arsenio na agua: ")
print(f"{mae_arsenio_agua:.4f}")
