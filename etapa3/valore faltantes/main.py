import pandas as pd

# -----------------------------------------------
# 2) Tratamento de Valores Faltantes — checagem
# -----------------------------------------------

df = pd.read_csv('features_audio_INSETO_AudioFlux.csv')

print(f"Shape original: {df.shape}")
print(f"Total de linhas: {len(df)}")
print()

# -----------------------------------------------
# Checa quantos valores faltantes existem por coluna
# -----------------------------------------------
nulos_por_coluna = df.isnull().sum()
nulos_por_coluna = nulos_por_coluna[nulos_por_coluna > 0]

if len(nulos_por_coluna) == 0:
    print("Nenhum valor faltante encontrado em nenhuma coluna.")
else:
    print("Colunas com valores faltantes:")
    print(nulos_por_coluna)

print()

# -----------------------------------------------
# Checa quantas LINHAS têm pelo menos um valor faltante
# -----------------------------------------------
linhas_com_nulo = df[df.isnull().any(axis=1)]
qtd_linhas_nulo = len(linhas_com_nulo)
pct_linhas_nulo = round(qtd_linhas_nulo / len(df) * 100, 2)

print(f"Linhas com pelo menos 1 valor faltante: {qtd_linhas_nulo}")
print(f"Percentual do dataset: {pct_linhas_nulo}%")

if qtd_linhas_nulo > 0:
    print("\nArquivos afetados:")
    print(linhas_com_nulo['filename'].tolist())

print()

# -----------------------------------------------
# Decisão: se for poucos (< 5% do dataset), remove
# Caso contrário, preenche com a média da coluna
# -----------------------------------------------
LIMITE_PCT = 10.0  # limite definido pelo grupo

if qtd_linhas_nulo == 0:
    print("Nenhuma ação necessária — dataset não tem valores faltantes.")
    df_tratado = df

elif pct_linhas_nulo < LIMITE_PCT:
    print(f"Poucos valores faltantes ({pct_linhas_nulo}% < {LIMITE_PCT}%) — removendo linhas.")
    df_tratado = df.dropna()
    print(f"Linhas removidas: {qtd_linhas_nulo}")
    print(f"Shape após remoção: {df_tratado.shape}")

else:
    print(f"Muitos valores faltantes ({pct_linhas_nulo}% >= {LIMITE_PCT}%) — preenchendo com a média.")
    df_tratado = df.fillna(df.mean(numeric_only=True))
    print(f"Shape após preenchimento: {df_tratado.shape}")

# -----------------------------------------------
# Salva o resultado
# -----------------------------------------------
df_tratado.to_csv('features_audio_INSETO_sem_nulos.csv', index=False)
print(f"\nSalvo: features_audio_INSETO_sem_nulos.csv")