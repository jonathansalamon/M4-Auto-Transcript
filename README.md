
# 🚀 Transcripteur M4 Pro (Optimisé GPU & MLX)

ATTENTION: Ce projet est entièrement généré par l'IA Gemini Pro

Ce script est une version haute performance du transcripteur audio/vidéo, spécifiquement conçue pour exploiter la puissance des puces **Apple Silicon (M1, M2, M3, M4)**, avec une optimisation maximale pour le **MacBook Pro M4 Pro**.

## ✨ Points forts de la version M4
- **Transcription MLX** : Utilise le framework d'Apple pour une transcription via GPU jusqu'à 10x plus rapide qu'en CPU.
- **Diarisation MPS** : Identification des voix accélérée par Metal (MPS) pour soulager le processeur.
- **Regroupement Intelligent** : Fusionne automatiquement les blocs de texte consécutifs d'un même locuteur pour une lecture fluide.
- **Chronométrie par étape** : Affiche en temps réel le temps pris par la transcription, la diarisation et la fusion.
- **Stabilité accrue** : Gestion robuste des objets `DiarizeOutput` pour éviter les erreurs de fusion sur Mac.

## 📋 Prérequis système
- **Matériel** : Mac avec puce Apple Silicon (M4 Pro recommandé).
- **OS** : macOS Sonoma ou plus récent.
- **Dépendances** : `ffmpeg` installé via Homebrew (`brew install ffmpeg`).

## 🔐 Configuration Hugging Face
Le script nécessite un accès aux modèles de séparation des voix de **Pyannote**.
1. Créez un compte sur [Hugging Face](https://huggingface.co/).
2. Acceptez les conditions d'utilisation pour :
   - [Pyannote Segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [Pyannote Speaker Diarization 3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [Speaker Diarization Community 1](https://huggingface.co/pyannote/speaker-diarization-community-1)
3. Générez un jeton (Token) dans vos paramètres et exportez le en variable d'environnement (étape 5 ci-dessous).

## 🛠️ Installation

Pour éviter les erreurs de bibliothèques C++ (`Symbol not found`), suivez exactement cet ordre d'installation dans votre environnement virtuel :

```bash
# 1. Activation de l'environnement
source whisper_env/bin/activate

# 2. Installation des piliers de calcul (Versions synchronisées obligatoires)
pip uninstall -y torch torchaudio
pip install torch==2.5.1 torchaudio==2.5.1

# 3. Installation des moteurs de transcription et audio
pip install mlx mlx-whisper soundfile pandas
pip install git+https://github.com/m-bain/whisperx.git
# 4. Calcul des tokens pour le contexte fourni
pip install tiktoken

# 5. Variable d'environnement
export HF_TOKEN="your-huggingface-token"
```

## 🚀 Utilisation

Lancez le script en passant votre fichier audio ou vidéo en paramètre :

```bash
python transcripteur.py "chemin/vers/ma_video.mp4"
```

Le script demandera ensuite de décrire votre contexte, vous pouvez écrire votre texte ou passer un fichier.

### Paramètres modifiables
Dans le script `transcripteur.py`, vous pouvez ajuster :
- `LANGUE_FICHIER = "fr"` : Force la langue pour éviter la phase de détection automatique (ou None pour l'auto-détection).
- `MODELE_WHISPER` : Par défaut sur `large-v3-turbo` pour le meilleur ratio vitesse/précision sur M4.

## 📊 Performance attendue (M4 Pro)
| Étape | Moteur | Utilisation Matérielle |
| :--- | :--- | :--- |
| **Transcription** | MLX | GPU (Cœurs graphiques) |
| **Diarisation** | Pyannote | MPS (Framework Metal) |
| **Fusion** | Algorithme M4 | RAM Unifiée |

## ⚠️ Dépannage
- **"Inconnu" s'affiche partout** : Vérifiez que la dépendance `pandas` est bien installée. Le script l'utilise pour convertir les données de voix.
- **Erreur de Jeton (403 Forbidden)** : Assurez-vous d'avoir accepté les conditions sur les **trois** liens Pyannote mentionnés plus haut.
- **Arrêt forcé** : Si le script ne répond plus à `Ctrl+C`, utilisez : `pkill -9 -f transcripteur.py`.