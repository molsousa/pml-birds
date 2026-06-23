import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv('features_audio_INSETO_sem_nulos.csv')

print("Tipos de dados antes da conversão:")
print(df.dtypes)
print()

# -----------------------------------------------
# Identifica colunas categóricas (texto)
# -----------------------------------------------
colunas_texto = df.select_dtypes(include=['object']).columns.tolist()
print(f"Colunas de texto encontradas: {colunas_texto}")

# -----------------------------------------------
# 'filename' é só identificador — não vira feature numérica,
# mas guardamos para referência futura
# -----------------------------------------------

# -----------------------------------------------
# 'classe' — converte para número (Insecta = 0, por exemplo)
# -----------------------------------------------
le_classe = LabelEncoder()
df['classe_num'] = le_classe.fit_transform(df['classe'])

print("\nMapeamento de classe:")
for classe, num in zip(le_classe.classes_, le_classe.transform(le_classe.classes_)):
    print(f"  {classe} -> {num}")

# -----------------------------------------------
# 'especie' — converte para número (Giant Cicada=0, Guyalna=1, Prionacris=2)
# Esse é o atributo que vamos usar como rótulo (y)
# -----------------------------------------------
le_especie = LabelEncoder()
df['especie_num'] = le_especie.fit_transform(df['especie'])

print("\nMapeamento de espécie:")
for especie, num in zip(le_especie.classes_, le_especie.transform(le_especie.classes_)):
    print(f"  {especie} -> {num}")

# -----------------------------------------------
# 'primary_label' — verifica se já é numérico ou precisa converter
# -----------------------------------------------
print(f"\nTipo de primary_label: {df['primary_label'].dtype}")

if df['primary_label'].dtype == 'object':
    le_label = LabelEncoder()
    df['primary_label_num'] = le_label.fit_transform(df['primary_label'])
else:
    df['primary_label_num'] = df['primary_label']

# -----------------------------------------------
# Salva o CSV com as colunas convertidas
# -----------------------------------------------
df.to_csv('features_audio_INSETO_convertido.csv', index=False)

print("\nTipos de dados depois da conversão:")
print(df.dtypes)
print(f"\nSalvo: features_audio_INSETO_convertido.csv")
print(f"Shape: {df.shape}")