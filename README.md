# 🚀 Transcripteur M4 Pro (Optimisé GPU & MLX)

ATTENTION : Ce projet est entièrement généré par l'IA Gemini Pro.

Ce script est une version haute performance du transcripteur audio/vidéo, spécifiquement conçue pour exploiter la puissance des puces **Apple Silicon (M1, M2, M3, M4)**, avec une optimisation maximale pour le **MacBook Pro M4 Pro**.

## ✨ Points forts de la version M4
- **Transcription MLX** : Utilise le framework d'Apple pour une transcription via GPU jusqu'à 10x plus rapide qu'en CPU.
- **Diarisation Nouvelle Génération** : Utilise le modèle `Community-1` de Pyannote (v4.x) avec une accélération hybride Metal/CPU (Fallback) pour une stabilité absolue.
- **Compatibilité Audio Universelle** : Lecture native à la volée des formats `.m4a`, `.mp4`, `.mp3` grâce à une intégration profonde de FFmpeg.
- **Gestionnaire de Contexte Intelligent** : Permet l'injection de fichiers `.txt` de vocabulaire avec un compteur de tokens (`tiktoken`) pour ne jamais dépasser les limites de l'IA.
- **Regroupement Intelligent** : Fusionne automatiquement les blocs de texte consécutifs d'un même locuteur pour une lecture fluide.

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
3. Générez un jeton (Token) dans vos paramètres.

## 🛠️ Installation

Nous utilisons des bibliothèques très spécifiques pour éviter les crashs sur puce Apple. Suivez cet ordre d'installation dans votre environnement virtuel :

```bash
# 1. Activation de l'environnement
source whisper_env/bin/activate

# 2. Nettoyage des anciennes dépendances conflictuelles (si vous mettez à jour le projet)
pip uninstall -y whisperx torchaudio

# 3. Installation du moteur MLX et des outils de calcul mathématique
pip install mlx mlx-whisper numpy pandas torch==2.5.1

# 4. Installation du modèle vocal de nouvelle génération
pip install pyannote.audio

# 5. Installation du compteur de tokens pour le contexte interactif
pip install tiktoken
```

## 🚀 Utilisation

Lancez le script en passant votre fichier audio ou vidéo en paramètre :

```bash
export HF_TOKEN="your-huggingface-token"
python transcripteur.py "chemin/vers/ma_video.mp4"
```

Le script se mettra en pause et vous demandera de décrire votre contexte. Vous pouvez écrire votre texte manuellement dans le terminal ou **glisser-déposer un fichier .txt** contenant votre vocabulaire métier.

### Paramètres modifiables
Dans le script `transcripteur.py`, vous pouvez ajuster :
- `LANGUE_FICHIER = "fr"` : Force la langue pour éviter la phase de détection automatique (ou `None` pour l'auto-détection).
- `MODELE_WHISPER` : Vous pouvez choisir parmi ces options optimisées MLX selon vos besoins :
  - `"mlx-community/whisper-large-v3-turbo"` : Le plus rapide.
  - `"mlx-community/whisper-large-v3-mlx"` : La version complète (Moins de fautes d'orthographe en français).
  - `"mlx-community/whisper-large-v2-mlx"` : L'ancienne version complète, réputée excellente pour les accents et la grammaire française.