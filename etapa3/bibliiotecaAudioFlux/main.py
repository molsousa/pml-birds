import audioflux as af
import numpy as np
import pandas as pd
import os
import soundfile as sf
from audioflux.type import SpectralFilterBankScaleType, SpectralDataType


def extrair_features(caminho_audio):
    """
    Extrai features de áudio usando a API correta do AudioFlux 0.1.9.

    Referências:
      - BFT:      https://audioflux.top/transforms/bft.html
      - XXCC:     https://audioflux.top/feature/xxcc.html  (substitui MFCC)
      - Spectral: https://audioflux.top/feature/spectral.html
    """

    # Carrega o áudio (soundfile aceita .ogg nativamente)
    audio_arr, sr = sf.read(caminho_audio)

    # Converte para mono se estéreo
    if audio_arr.ndim > 1:
        audio_arr = audio_arr.mean(axis=1)

    # Converte para float32 (exigido pelo AudioFlux)
    audio_arr = audio_arr.astype(np.float32)

    # Padroniza para 5 segundos
    target_len = sr * 5
    if len(audio_arr) > target_len:
        audio_arr = audio_arr[:target_len]
    else:
        audio_arr = np.pad(audio_arr, (0, target_len - len(audio_arr)))

    features = {}

    # ------------------------------------------------------------------
    # 1. BFT — Based Fourier Transform com escala Mel
    #    Ref: https://audioflux.top/transforms/bft.html
    # ------------------------------------------------------------------
    bft_obj = af.BFT(
        num=128,
        radix2_exp=12,
        samplate=sr,
        scale_type=SpectralFilterBankScaleType.MEL,
        data_type=SpectralDataType.POWER   # usa magnitude ao quadrado
    )
    spec_arr = bft_obj.bft(audio_arr)       # .bft() — método correto na 0.1.9
    spec_arr = np.abs(spec_arr)             # garante valores positivos

    # ------------------------------------------------------------------
    # 2. XXCC — extrai MFCC (13 coeficientes)
    #    Ref: https://audioflux.top/feature/xxcc.html
    #    Na versão 0.1.9 não existe af.MFCC, usa-se af.XXCC
    # ------------------------------------------------------------------
    xxcc_obj = af.XXCC(bft_obj.num)
    xxcc_obj.set_time_length(time_length=spec_arr.shape[1])
    mfcc_arr = xxcc_obj.xxcc(spec_arr, cc_num=13)   # shape: (13, frames)

    for i in range(13):
        features[f'mfcc_{i}_mean'] = float(np.mean(mfcc_arr[i]))
        features[f'mfcc_{i}_std']  = float(np.std(mfcc_arr[i]))

    # ------------------------------------------------------------------
    # 3. Spectral — features espectrais
    #    Ref: https://audioflux.top/feature/spectral.html
    # ------------------------------------------------------------------
    spectral_obj = af.Spectral(
        num=bft_obj.num,
        fre_band_arr=bft_obj.get_fre_band_arr()
    )
    spectral_obj.set_time_length(time_length=spec_arr.shape[1])

    # Centroid — "centro de massa" das frequências
    centroid_arr = spectral_obj.centroid(spec_arr)
    features['spectral_centroid_mean'] = float(np.mean(centroid_arr))
    features['spectral_centroid_std']  = float(np.std(centroid_arr))

    # Rolloff — frequência abaixo da qual está X% da energia
    rolloff_arr = spectral_obj.rolloff(spec_arr)
    features['spectral_rolloff_mean'] = float(np.mean(rolloff_arr))
    features['spectral_rolloff_std']  = float(np.std(rolloff_arr))

    # Flatness — quão "ruidoso" vs "tonal" é o som
    flatness_arr = spectral_obj.flatness(spec_arr)
    features['spectral_flatness_mean'] = float(np.mean(flatness_arr))
    features['spectral_flatness_std']  = float(np.std(flatness_arr))

    # RMS — energia/volume médio
    rms_arr = spectral_obj.rms(spec_arr)
    features['rms_mean'] = float(np.mean(rms_arr))
    features['rms_std']  = float(np.std(rms_arr))

    # Bandwidth — largura de banda espectral
    bw_arr = spectral_obj.band_width(spec_arr)
    features['bandwidth_mean'] = float(np.mean(bw_arr))
    features['bandwidth_std']  = float(np.std(bw_arr))

    # Entropy — complexidade do espectro
    entropy_arr = spectral_obj.entropy(spec_arr)
    features['entropy_mean'] = float(np.mean(entropy_arr))
    features['entropy_std']  = float(np.std(entropy_arr))

    # ------------------------------------------------------------------
    # 4. Zero Crossing Rate — calculado manualmente no sinal temporal
    # ------------------------------------------------------------------
    zcr = np.sum(np.diff(np.sign(audio_arr)) != 0) / len(audio_arr)
    features['zcr'] = float(zcr)

    return features


# -----------------------------------------------
# LOOP PRINCIPAL
# -----------------------------------------------

df_original = pd.read_csv('train.csv')

# Filtra só insetos — verifique a grafia exata com value_counts()
print("Valores únicos em class_name:", df_original['class_name'].unique())
df_insetos = df_original[df_original['class_name'] == 'Insecta'].copy()

print(f"\nTotal de áudios de inseto no CSV: {len(df_insetos)}")
print(df_insetos['common_name'].value_counts())

pasta_audios = 'train_audio'
linhas = []
total = len(df_insetos)

for idx, (_, row) in enumerate(df_insetos.iterrows()):
    # A coluna 'filename' já tem o caminho relativo: '760266/iNat175194.ogg'
    caminho = os.path.join(pasta_audios, row['filename'])

    if not os.path.exists(caminho):
        print(f"[{idx+1}/{total}] ✗ Não encontrado: {caminho}")
        continue

    try:
        features = extrair_features(caminho)
        features['filename']      = row['filename']
        features['primary_label'] = row['primary_label']
        features['especie']       = row['common_name']
        features['classe']        = row['class_name']
        linhas.append(features)
        print(f"[{idx+1}/{total}] ✓ {row['filename']}")
    except Exception as e:
        print(f"[{idx+1}/{total}] ✗ Erro em {row['filename']}: {e}")

df_features = pd.DataFrame(linhas)
df_features.to_csv('features_audio_INSETO.csv', index=False)
print(f"\nSalvo! {len(df_features)} áudios processados.")
print(f"Shape do CSV gerado: {df_features.shape}")