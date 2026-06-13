import librosa
import numpy as np
import pandas as pd
import os


def extrair_features(caminho_audio):
    """
    Extrai features de áudio usando librosa.

    Referência: https://librosa.org/doc/latest/feature.html
    """

    # Carrega o áudio — mono=True já converte stereo pra mono
    # sr=22050 é a taxa padrão do librosa, duration=5 pega só os primeiros 5 segundos
    audio, sr = librosa.load(caminho_audio, sr=22050, mono=True, duration=5.0)

    # Padroniza para exatamente 5 segundos (110250 amostras)
    target_len = sr * 5
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))

    features = {}

    # ------------------------------------------------------------------
    # 1. MFCC — impressão digital do som (13 coeficientes)
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.mfcc.html
    # ------------------------------------------------------------------
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    for i in range(13):
        features[f'mfcc_{i}_mean'] = float(np.mean(mfcc[i]))
        features[f'mfcc_{i}_std'] = float(np.std(mfcc[i]))

    # ------------------------------------------------------------------
    # 2. Chroma — conteúdo harmônico/tonal (12 notas musicais)
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.chroma_stft.html
    # ------------------------------------------------------------------
    chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
    for i in range(12):
        features[f'chroma_{i}_mean'] = float(np.mean(chroma[i]))
        features[f'chroma_{i}_std'] = float(np.std(chroma[i]))

    # ------------------------------------------------------------------
    # 3. Mel Spectrogram — energia por faixa de frequência (128 bandas)
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.melspectrogram.html
    # ------------------------------------------------------------------
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)  # converte para decibéis
    features['mel_mean'] = float(np.mean(mel_db))
    features['mel_std'] = float(np.std(mel_db))
    features['mel_min'] = float(np.min(mel_db))
    features['mel_max'] = float(np.max(mel_db))

    # ------------------------------------------------------------------
    # 4. Spectral Centroid — grave vs agudo
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.spectral_centroid.html
    # ------------------------------------------------------------------
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
    features['spectral_centroid_mean'] = float(np.mean(centroid))
    features['spectral_centroid_std'] = float(np.std(centroid))

    # ------------------------------------------------------------------
    # 5. Spectral Bandwidth — largura da faixa de frequência
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.spectral_bandwidth.html
    # ------------------------------------------------------------------
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
    features['spectral_bandwidth_mean'] = float(np.mean(bandwidth))
    features['spectral_bandwidth_std'] = float(np.std(bandwidth))

    # ------------------------------------------------------------------
    # 6. Spectral Rolloff — onde o som "acaba"
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.spectral_rolloff.html
    # ------------------------------------------------------------------
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
    features['spectral_rolloff_mean'] = float(np.mean(rolloff))
    features['spectral_rolloff_std'] = float(np.std(rolloff))

    # ------------------------------------------------------------------
    # 7. Spectral Flatness — tonal vs ruidoso
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.spectral_flatness.html
    # ------------------------------------------------------------------
    flatness = librosa.feature.spectral_flatness(y=audio)
    features['spectral_flatness_mean'] = float(np.mean(flatness))
    features['spectral_flatness_std'] = float(np.std(flatness))

    # ------------------------------------------------------------------
    # 8. RMS Energy — volume
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.rms.html
    # ------------------------------------------------------------------
    rms = librosa.feature.rms(y=audio)
    features['rms_mean'] = float(np.mean(rms))
    features['rms_std'] = float(np.std(rms))

    # ------------------------------------------------------------------
    # 9. Zero Crossing Rate — frequência rápida
    #    Ref: https://librosa.org/doc/latest/generated/librosa.feature.zero_crossing_rate.html
    # ------------------------------------------------------------------
    zcr = librosa.feature.zero_crossing_rate(y=audio)
    features['zcr_mean'] = float(np.mean(zcr))
    features['zcr_std'] = float(np.std(zcr))

    # ------------------------------------------------------------------
    # 10. Spectral Contrast — diferença entre picos e vales do espectro
    #     Ref: https://librosa.org/doc/latest/generated/librosa.feature.spectral_contrast.html
    # ------------------------------------------------------------------
    contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
    for i in range(contrast.shape[0]):
        features[f'contrast_{i}_mean'] = float(np.mean(contrast[i]))
        features[f'contrast_{i}_std'] = float(np.std(contrast[i]))

    # ------------------------------------------------------------------
    # 11. Tonnetz — relações tonais e harmônicas
    #     Ref: https://librosa.org/doc/latest/generated/librosa.feature.tonnetz.html
    # ------------------------------------------------------------------
    harmonic = librosa.effects.harmonic(audio)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
    for i in range(tonnetz.shape[0]):
        features[f'tonnetz_{i}_mean'] = float(np.mean(tonnetz[i]))
        features[f'tonnetz_{i}_std'] = float(np.std(tonnetz[i]))

    return features


# -----------------------------------------------
# LOOP PRINCIPAL
# -----------------------------------------------

df_original = pd.read_csv('train.csv')

# Filtra só insetos
df_insetos = df_original[df_original['class_name'] == 'Insecta'].copy()

print(f"Total de áudios de inseto: {len(df_insetos)}")
print(df_insetos['common_name'].value_counts())
print()

pasta_audios = 'train_audio'
linhas = []
total = len(df_insetos)

for idx, (_, row) in enumerate(df_insetos.iterrows()):
    caminho = os.path.join(pasta_audios, row['filename'])

    if not os.path.exists(caminho):
        print(f"[{idx + 1}/{total}] ✗ Não encontrado: {caminho}")
        continue

    try:
        features = extrair_features(caminho)
        features['filename'] = row['filename']
        features['primary_label'] = row['primary_label']
        features['especie'] = row['common_name']
        features['classe'] = row['class_name']
        linhas.append(features)
        print(f"[{idx + 1}/{total}] ✓ {row['filename']}")
    except Exception as e:
        print(f"[{idx + 1}/{total}] ✗ Erro em {row['filename']}: {e}")

df_features = pd.DataFrame(linhas)
df_features.to_csv('features_audio_INSETO.csv', index=False)

print(f"\nSalvo! {len(df_features)} áudios processados.")
print(f"Shape do CSV: {df_features.shape}")
print(f"Colunas de features: {df_features.shape[1] - 4}")  # desconta as 4 de identificação