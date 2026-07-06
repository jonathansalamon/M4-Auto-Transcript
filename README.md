# 🚀 Transcripteur M4 Pro (Optimisé GPU & MLX)

ATTENTION : Ce projet est entièrement généré par l'IA Gemini Pro.

Ce script est une version haute performance du transcripteur audio/vidéo, spécifiquement conçue pour exploiter la puissance des puces **Apple Silicon (M1, M2, M3, M4)**, avec une optimisation maximale pour le **MacBook Pro M4 Pro**.

## ✨ Points forts de la version M4
- **Transcription MLX** : Utilise le framework d'Apple pour une transcription via GPU jusqu'à 10x plus rapide qu'en CPU.
- **Diarisation Nouvelle Génération** : Utilise le modèle `Community-1` de Pyannote (v4.x) avec une accélération hybride Metal/CPU (Fallback) pour une stabilité absolue.
- **Compatibilité Audio Universelle** : Lecture native à la volée des formats `.m4a`, `.mp4`, `.mp3` grâce à une intégration profonde de FFmpeg.
- **Interface 100% Interactive** : Choix de la langue, du modèle d'IA et injection de vocabulaire (via `.txt`) directement dans le terminal, sans jamais toucher au code.
- **Regroupement Intelligent** : Fusionne automatiquement les blocs de texte consécutifs d'un même locuteur et nettoie les tirets de dialogue pour une lecture fluide.

## 📋 Prérequis système
- **Matériel** : Mac avec puce Apple Silicon (M4 Pro recommandé).
- **OS** : macOS Sonoma ou plus récent.
- **Dépendances** : `ffmpeg` installé via Homebrew (`brew install ffmpeg`). *Obligatoire pour la conversion des fichiers M4A.*

## 🔐 Configuration Hugging Face
Le script nécessite un accès au nouveau modèle de séparation des voix de **Pyannote**.
1. Créez un compte sur [Hugging Face](https://huggingface.co/).
2. Acceptez les conditions d'utilisation pour :
   - [Pyannote Segmentation 3.0](https://huggingface.co/pyannote/segmentation-3.0) (Modèle de base)
   - [Speaker Diarization Community 1](https://huggingface.co/pyannote/speaker-diarization-community-1)
3. Générez un token HuggingFace dans vos paramètres.

## 🛠️ Installation

Nous utilisons des bibliothèques très spécifiques pour éviter les crashs sur puce Apple. Suivez cet ordre d'installation dans votre environnement virtuel :

```bash
# 1. Installation de FFMPEG
brew install ffmpeg@7
brew link ffmpeg@7 --force

# 2. Activation de l'environnement
source whisper_env/bin/activate

# 3. Nettoyage des anciennes dépendances conflictuelles (si vous mettez à jour le projet)
pip uninstall -y whisperx torchaudio

# 4. Installation du moteur MLX et des outils de calcul mathématique
pip install mlx mlx-whisper numpy pandas torch==2.5.1

# 5. Installation du modèle vocal de nouvelle génération
pip install pyannote.audio

# 6. Installation du compteur de tokens pour le contexte interactif
pip install tiktoken
```

## 🚀 Utilisation

Lancez le script en passant votre fichier audio ou vidéo en paramètre :

```bash
export HF_TOKEN="your-huggingface-token"
python transcripteur.py "chemin/vers/ma_video.mp4"
```

Le script vous guidera alors étape par étape dans le terminal :
1. **La Langue** : Tapez `fr` pour forcer le français, ou appuyez sur Entrée pour laisser l'IA deviner.
2. **Le Modèle Whisper** : 
   - **1. Turbo** : Le plus rapide, idéal pour l'anglais ou les brouillons.
   - **2. Large V3** : La version complète, excellente précision globale.
   - **3. Large V2** : La version de référence, réputée pour faire très peu de fautes d'orthographe et de grammaire en français.
3. **Le Contexte** : Glissez-déposez un fichier `.txt` contenant les prénoms et le jargon de la réunion, ou tapez-les directement. Le script vérifiera automatiquement que votre texte ne dépasse pas la limite de mémoire de l'IA.