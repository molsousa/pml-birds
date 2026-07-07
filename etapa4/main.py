import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score,
                             recall_score, f1_score)
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('features_audio_INSETO_normalizado.csv.xls')

print(f"Shape do dataset: {df.shape}")
print(f"\nDistribuição das classes:")
print(df['especie'].value_counts())


colunas_id = ['filename', 'primary_label', 'especie', 'classe',
              'classe_num', 'primary_label_num']

colunas_features = [c for c in df.columns if c not in colunas_id
                    and c != 'especie_num']

X = df[colunas_features]
y = df['especie_num']

nomes_classes = ['Giant Cicada', 'Guyalna cuta', 'Prionacris erosa']


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTreino: {X_train.shape[0]} amostras")
print(f"Teste:  {X_test.shape[0]} amostras")


algoritmos = {
    'SVM': SVC(
        kernel='rbf',
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
    'KNN': KNeighborsClassifier(
        n_neighbors=5
    )
}


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

metricas_cv = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

resultados_gerais = []

for nome, modelo in algoritmos.items():
    print(f"\n{'='*55}")
    print(f"  {nome}")
    print(f"{'='*55}")


    cv_resultados = cross_validate(
        modelo, X_train, y_train,
        cv=cv,
        scoring={
            'accuracy':  'accuracy',
            'precision': 'precision_macro',
            'recall':    'recall_macro',
            'f1':        'f1_macro'
        }
    )

    acc_cv  = cv_resultados['test_accuracy'].mean()
    prec_cv = cv_resultados['test_precision'].mean()
    rec_cv  = cv_resultados['test_recall'].mean()
    f1_cv   = cv_resultados['test_f1'].mean()

    print(f"\nValidação Cruzada — 5 folds (conjunto de treino):")
    print(f"  Acurácia:  {acc_cv:.4f} ± {cv_resultados['test_accuracy'].std():.4f}")
    print(f"  Precisão:  {prec_cv:.4f} ± {cv_resultados['test_precision'].std():.4f}")
    print(f"  Recall:    {rec_cv:.4f} ± {cv_resultados['test_recall'].std():.4f}")
    print(f"  F1-Score:  {f1_cv:.4f} ± {cv_resultados['test_f1'].std():.4f}")


    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)

    acc_test  = accuracy_score(y_test, y_pred)
    prec_test = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec_test  = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_test   = f1_score(y_test, y_pred, average='macro', zero_division=0)

    print(f"\nAvaliação no conjunto de teste (20%):")
    print(f"  Acurácia:  {acc_test:.4f}")
    print(f"  Precisão:  {prec_test:.4f}")
    print(f"  Recall:    {rec_test:.4f}")
    print(f"  F1-Score:  {f1_test:.4f}")

    print(f"\nRelatório por espécie (conjunto de teste):")
    print(classification_report(y_test, y_pred,
                                target_names=nomes_classes,
                                zero_division=0))

    resultados_gerais.append({
        'Algoritmo':      nome,
        'Acurácia CV':    round(acc_cv,  4),
        'Precisão CV':    round(prec_cv, 4),
        'Recall CV':      round(rec_cv,  4),
        'F1 CV':          round(f1_cv,   4),
        'Acurácia Teste': round(acc_test,  4),
        'Precisão Teste': round(prec_test, 4),
        'Recall Teste':   round(rec_test,  4),
        'F1 Teste':       round(f1_test,   4),
    })


    cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=nomes_classes,
        yticklabels=nomes_classes,
        ax=ax
    )
    ax.set_xlabel('Previsto pelo modelo', fontsize=11)
    ax.set_ylabel('Real', fontsize=11)
    ax.set_title(f'Matriz de Confusão — {nome}', fontsize=13)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()

    nome_arquivo = f'matriz_{nome.lower().replace(" ", "_")}.png'
    plt.savefig(nome_arquivo, dpi=150, bbox_inches='tight')
    plt.close()  
    print(f"Matriz salva: {nome_arquivo}")


print(f"\n{'='*55}")
print("  Comparação Final — Validação Cruzada vs Teste")
print(f"{'='*55}")

df_resultados = pd.DataFrame(resultados_gerais)
df_resultados = df_resultados.sort_values('F1 Teste', ascending=False)
print(df_resultados.to_string(index=False))


fig, axes = plt.subplots(1, 2, figsize=(14, 5))


x = np.arange(len(df_resultados))
largura = 0.2

axes[0].bar(x - largura*1.5, df_resultados['Acurácia CV'],
            largura, label='Acurácia', color='#4C9BE8')
axes[0].bar(x - largura*0.5, df_resultados['Precisão CV'],
            largura, label='Precisão', color='#57C4A0')
axes[0].bar(x + largura*0.5, df_resultados['Recall CV'],
            largura, label='Recall',   color='#E8924C')
axes[0].bar(x + largura*1.5, df_resultados['F1 CV'],
            largura, label='F1-Score', color='#A97FD4')
axes[0].set_xticks(x)
axes[0].set_xticklabels(df_resultados['Algoritmo'], fontsize=11)
axes[0].set_title('Validação Cruzada (5 folds)', fontsize=13)
axes[0].set_ylabel('Score', fontsize=11)
axes[0].set_ylim(0, 1.15)
axes[0].legend(fontsize=9)
axes[0].yaxis.grid(True, linestyle='--', alpha=0.6)
axes[0].set_axisbelow(True)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

axes[1].bar(x - largura*1.5, df_resultados['Acurácia Teste'],
            largura, label='Acurácia', color='#4C9BE8')
axes[1].bar(x - largura*0.5, df_resultados['Precisão Teste'],
            largura, label='Precisão', color='#57C4A0')
axes[1].bar(x + largura*0.5, df_resultados['Recall Teste'],
            largura, label='Recall',   color='#E8924C')
axes[1].bar(x + largura*1.5, df_resultados['F1 Teste'],
            largura, label='F1-Score', color='#A97FD4')
axes[1].set_xticks(x)
axes[1].set_xticklabels(df_resultados['Algoritmo'], fontsize=11)
axes[1].set_title('Conjunto de Teste (20%)', fontsize=13)
axes[1].set_ylabel('Score', fontsize=11)
axes[1].set_ylim(0, 1.15)
axes[1].legend(fontsize=9)
axes[1].yaxis.grid(True, linestyle='--', alpha=0.6)
axes[1].set_axisbelow(True)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.suptitle('Comparação dos Algoritmos', fontsize=15)
plt.tight_layout()
plt.savefig('comparacao_algoritmos.png', dpi=150, bbox_inches='tight')
plt.show()
print("\nGráfico salvo: comparacao_algoritmos.png")
