import pandas as pd
import numpy as np
from scipy import stats
from typing import Optional, Tuple

def gerar_flags_qualidade_csv(
    caminho_entrada: str,
    caminho_saida: str,
    coluna_classe: str = 'primary_label',
    metodo_outlier: str = 'iqr',
    fator_iqr: float = 1.5,
    zscore_thresh: float = 3.0,
    excluir_colunas: Optional[list] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analisa um CSV de features contínuas e gera um novo CSV com três colunas
    booleanas adicionais indicando problemas de qualidade:

        __tem_faltante  -> True se a linha tem ao menos um NaN nas features.
        __duplicata     -> True se a linha é duplicata exata (mantendo a 1ª).
        __outlier       -> True se a linha é outlier em relação à sua classe.

    Nenhuma linha é removida. As colunas de metadados (filename, labels etc.)
    são ignoradas na detecção.

    Parâmetros:
    -----------
    caminho_entrada : str
        CSV original com features.
    caminho_saida : str
        Caminho para salvar o CSV enriquecido com as flags.
    coluna_classe : str
        Coluna que define os grupos para detecção de outliers.
    metodo_outlier : 'iqr' ou 'zscore'
    fator_iqr : float (default 1.5)
    zscore_thresh : float (default 3.0)
    excluir_colunas : list
        Colunas a ignorar completamente. Por padrão protege:
        'filename', 'primary_label', 'especie', 'classe'.

    Retorna:
    --------
    df_flags : pd.DataFrame
        DataFrame original com as colunas '__tem_faltante', '__duplicata', '__outlier'.
    resumo_classes : pd.DataFrame
        Resumo detalhado por classe com contagens de faltantes, duplicatas e outliers.
    """
    df = pd.read_csv(caminho_entrada)
    total = len(df)
    print(f"Dataset carregado: {total} linhas, {df.shape[1]} colunas.")

    # ------------------------------------------------------------
    # 1. Definir colunas de features (numéricas, excluindo metadados)
    # ------------------------------------------------------------
    if excluir_colunas is None:
        excluir_colunas = ['filename', 'primary_label', 'especie', 'classe']
    if coluna_classe not in excluir_colunas:
        excluir_colunas.append(coluna_classe)

    colunas_features = [c for c in df.select_dtypes(include=[np.number]).columns 
                        if c not in excluir_colunas]

    if not colunas_features:
        raise ValueError("Nenhuma coluna numérica de feature encontrada após exclusões.")
    print(f"Features analisadas: {len(colunas_features)} colunas.")
    print(f"Classes distintas: {df[coluna_classe].nunique()}\n")

    # ------------------------------------------------------------
    # 2. Valores faltantes (NaN) nas features
    # ------------------------------------------------------------
    df['__tem_faltante'] = df[colunas_features].isnull().any(axis=1)
    n_faltantes = df['__tem_faltante'].sum()
    print(f"Linhas com NaN (global): {n_faltantes} ({100*n_faltantes/total:.2f}%)")

    # ------------------------------------------------------------
    # 3. Duplicatas exatas (considerando apenas as features)
    # ------------------------------------------------------------
    df['__duplicata'] = df[colunas_features].duplicated(keep='first')
    n_duplicatas = df['__duplicata'].sum()
    print(f"Linhas duplicadas (global): {n_duplicatas} ({100*n_duplicatas/total:.2f}%)")

    # ------------------------------------------------------------
    # 4. Outliers por classe
    # ------------------------------------------------------------
    outlier_global = pd.Series(False, index=df.index)

    for classe, grupo in df.groupby(coluna_classe):
        idx = grupo.index
        n = len(grupo)
        if n < 4:
            continue   # grupo muito pequeno para análise de outlier

        flags_classe = pd.DataFrame(False, index=idx, columns=colunas_features)

        for col in colunas_features:
            serie = grupo[col].dropna()
            if len(serie) < 4:
                continue

            if metodo_outlier == 'iqr':
                Q1 = serie.quantile(0.25)
                Q3 = serie.quantile(0.75)
                IQR = Q3 - Q1
                lim_inf = Q1 - fator_iqr * IQR
                lim_sup = Q3 + fator_iqr * IQR
                mask = (grupo[col] < lim_inf) | (grupo[col] > lim_sup)
            elif metodo_outlier == 'zscore':
                z = np.abs(stats.zscore(serie, nan_policy='omit'))
                mask = pd.Series(False, index=grupo.index)
                mask[serie.index] = z > zscore_thresh
            else:
                raise ValueError("Método deve ser 'iqr' ou 'zscore'")

            flags_classe[col] = mask

        outlier_classe = flags_classe.any(axis=1)
        outlier_global.loc[idx] = outlier_classe

    df['__outlier'] = outlier_global
    n_outliers = outlier_global.sum()
    print(f"Linhas com outlier (global): {n_outliers} ({100*n_outliers/total:.2f}%)\n")

    # ------------------------------------------------------------
    # 5. Construir resumo detalhado por classe
    # ------------------------------------------------------------
    resumo = []
    for classe, grupo in df.groupby(coluna_classe):
        n = len(grupo)
        n_falt = grupo['__tem_faltante'].sum()
        n_dup  = grupo['__duplicata'].sum()
        n_out  = grupo['__outlier'].sum()
        # A classe foi ignorada na detecção de outlier se tiver < 4 amostras
        ignorada = n < 4

        resumo.append({
            'classe': classe,
            'n_amostras': n,
            'n_faltantes': n_falt,
            'pct_faltantes': 100 * n_falt / n if n > 0 else 0.0,
            'n_duplicatas': n_dup,
            'pct_duplicatas': 100 * n_dup / n if n > 0 else 0.0,
            'n_outliers': n_out,
            'pct_outliers': 100 * n_out / n if n > 0 else 0.0,
            'ignorada_outlier': ignorada
        })

    df_resumo = pd.DataFrame(resumo).sort_values('classe').reset_index(drop=True)

    print("=" * 70)
    print("RESUMO POR CLASSE (valores faltantes, duplicatas, outliers)")
    print("=" * 70)
    print(df_resumo.to_string(index=False))
    print("=" * 70)

    # ------------------------------------------------------------
    # Salvar CSV final
    # ------------------------------------------------------------
    df.to_csv(caminho_saida, index=False)
    print(f"\nCSV com flags salvo em: {caminho_saida}")
    print("Colunas adicionadas: __tem_faltante, __duplicata, __outlier")

    return df, df_resumo


# ===== EXEMPLO DE USO =====
if __name__ == "__main__":
    df_flags, resumo_classes = gerar_flags_qualidade_csv(
        caminho_entrada="librosa/features_audio_INSETO.csv",
        caminho_saida="librosa/features_totais.csv",
        coluna_classe='primary_label',
        metodo_outlier='zscore',
        zscore_thresh=3.0,
    )

    # Opcional: salvar o resumo em CSV separado
    resumo_classes.to_csv("resumo_qualidade_por_classe.csv", index=False)
