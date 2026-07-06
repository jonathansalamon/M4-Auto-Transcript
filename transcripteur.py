import os
import time
import threading
import sys
import argparse
import mlx_whisper
import subprocess
import numpy as np
import torch
import pandas as pd
from pyannote.audio import Pipeline

# On autorise le Mac à jongler entre GPU et CPU pour éviter les bugs
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

class Chronometre:
    def __init__(self, message):
        self.message = message
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run)
        self.avancement = ""  # <-- Nouvelle variable pour le suivi [X/Y]

    def _run(self):
        start = time.time()
        while not self.stop_event.is_set():
            elapsed = int(time.time() - start)
            mins, secs = divmod(elapsed, 60)
            # Si un avancement est défini, on l'affiche juste après le message
            txt_progression = f" {self.avancement}" if self.avancement else ""
            sys.stdout.write(f"\r{self.message}{txt_progression} [Temps écoulé : {mins:02d}m {secs:02d}s] ...")
            sys.stdout.flush()
            time.sleep(1)
        sys.stdout.write("\r" + " " * 100 + "\r")
        sys.stdout.flush()

    def start(self): self.thread.start()
    def stop(self):
        self.stop_event.set()
        self.thread.join()

def formater_temps(s):
    h, r = divmod(int(s), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def formater_duree(secondes):
    if secondes < 60: return f"{secondes:.1f} secondes"
    return f"{int(secondes//60)}m {int(secondes%60)}s"

def sauvegarder_etat(segments, chemin, regroupement=False):
    """Sauvegarde les segments. Regroupe si demandé, en corrigeant les locuteurs via Whisper et nettoie les tirets."""
    if not segments: return
    
    data_to_save = segments
    if regroupement:
        data_to_save = []
        current = segments[0].copy()
        # Nettoyage du tout premier segment
        current['text'] = current['text'].strip().lstrip('-–').strip()
        for i in range(1, len(segments)):
            nxt = segments[i].copy()
            texte_suivant = nxt['text'].strip()
            
            # DÉTECTION DE DIALOGUE : Whisper utilise '-' ou '–'
            changement_voix_whisper = texte_suivant.startswith('-') or texte_suivant.startswith('–')

            # On efface le tiret
            if changement_voix_whisper:
                texte_suivant = texte_suivant.lstrip('-–').strip()
                nxt['text'] = texte_suivant
            
            # On fusionne SEULEMENT si c'est le même locuteur ET qu'il n'y a pas de tiret
            if nxt.get('speaker') == current.get('speaker') and not changement_voix_whisper:
                current['end'] = nxt['end']
                current['text'] = current['text'].strip() + " " + texte_suivant
            else:
                data_to_save.append(current)
                current = nxt
                
                # Si Pyannote s'est trompé (même locuteur malgré le tiret de réponse)
                if current.get('speaker') == data_to_save[-1].get('speaker') and changement_voix_whisper:
                    current['speaker'] = "Inconnu"
                    
        data_to_save.append(current)

    with open(chemin, "w", encoding="utf-8") as f:
        for s in data_to_save:
            f.write(f"[{formater_temps(s['start'])} - {formater_temps(s['end'])}] {s.get('speaker', 'En attente...')} :\n{s['text'].strip()}\n\n")

def charger_audio_robuste(chemin_fichier):
    """Utilise FFmpeg pour lire n'importe quel format (m4a, mp4, etc.) et le convertir pour l'IA."""
    sr = 16000 # Pyannote et Whisper travaillent de manière optimale à 16kHz
    commande = [
        "ffmpeg", "-nostdin", "-threads", "0", "-i", chemin_fichier,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-"
    ]
    try:
        # On lance FFmpeg silencieusement en arrière-plan
        out = subprocess.run(commande, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Erreur de lecture FFmpeg : {e.stderr.decode('utf-8', errors='ignore')}")
    
    # On transforme le son brut en tableau mathématique (Tenseur) pour PyTorch
    audio_np = np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
    waveform = torch.from_numpy(audio_np).unsqueeze(0)
    
    return waveform, sr

def fusionner(whisper_segments, diarize_output):
    segments_voix = []
    try:
        if hasattr(diarize_output, 'speaker_diarization'):
            annotation = diarize_output.speaker_diarization
            segments_voix = [{'start': s.start, 'end': s.end, 'speaker': l} for s, _, l in annotation.itertracks(yield_label=True)]
        elif hasattr(diarize_output, 'itertracks'):
            segments_voix = [{'start': s.start, 'end': s.end, 'speaker': l} for s, _, l in diarize_output.itertracks(yield_label=True)]
        elif hasattr(diarize_output, 'rows'):
            segments_voix = [dict(row._asdict()) if hasattr(row, '_asdict') else row for row in diarize_output.rows]
        else:
            segments_voix = list(diarize_output)
    except Exception as e: 
        print(f"\n⚠️ Erreur de lecture des voix : {e}")

    if not segments_voix: 
        print("\n❌ Avertissement : 0 voix détectée par Pyannote !")
        return whisper_segments
        
    print(f"-> {len(segments_voix)} segments vocaux détectés par l'IA.")

    for s in whisper_segments:
        s_start, s_end = s["start"], s["end"]
        scores = {}
        for v in segments_voix:
            v_start = v.get('start') if isinstance(v, dict) else getattr(v, 'start', 0)
            v_end = v.get('end') if isinstance(v, dict) else getattr(v, 'end', 0)
            v_speaker = v.get('speaker') if isinstance(v, dict) else getattr(v, 'speaker', 'Inconnu')
            overlap = min(s_end, v_end) - max(s_start, v_start)
            if overlap > 0:
                scores[v_speaker] = scores.get(v_speaker, 0) + overlap
        s["speaker"] = max(scores, key=scores.get) if scores else "Inconnu"
    return whisper_segments

def transcrire_et_diariser(fichier, contexte=None, modele="mlx-community/whisper-large-v3-turbo", langue=None):
    debut_global = time.time()
    nom_base = fichier.rsplit('.', 1)[0]
    
    print(f"\n🚀 ANALYSE DE L'ENREGISTREMENT - Fichier : - {os.path.basename(fichier)}\n" + "="*60)

    # --- ÉTAPE 1 : DIARISATION ---
    print("Étape 1/3 : Identification des voix (Community-1 via MPS)...")
    t1 = time.time()
    chrono = Chronometre("-> Analyse de la structure des voix")
    chrono.start()
    
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")
    pipeline.to(torch.device("mps"))
    
    # Lecture universelle de l'audio via FFmpeg
    waveform, sample_rate = charger_audio_robuste(fichier)
    diarize_out = pipeline({"waveform": waveform, "sample_rate": sample_rate})
    chrono.stop()
    print(f"-> ✔ Diarisation terminée en {formater_duree(time.time() - t1)}")

    # --- ÉTAPE 2 : REGROUPEMENT ET TRANSCRIPTION PAR BLOC ---
    print("\nÉtape 2/3 : Transcription par segment...")
    t2 = time.time()
    chrono = Chronometre("-> Analyse Whisper par segment")
    chrono.start()

    annotation = diarize_out.speaker_diarization
    segments_voix = []
    current_seg = None

    # Regroupement des segments de Pyannote
    for s, _, l in annotation.itertracks(yield_label=True):
        if current_seg is None:
            current_seg = {"start": s.start, "end": s.end, "speaker": l}
        elif current_seg["speaker"] == l and (s.start - current_seg["end"]) < 2.0: 
            # Même locuteur et moins de 2 secondes de silence -> on fusionne le segment audio
            current_seg["end"] = s.end
        else:
            segments_voix.append(current_seg)
            current_seg = {"start": s.start, "end": s.end, "speaker": l}
    if current_seg:
        segments_voix.append(current_seg)

    total_blocs = len(segments_voix)
    print(f"-> {total_blocs} blocs de parole identifiés. Début de la transcription...")

    final_segments = []
    waveform_np = waveform[0].numpy()  # Conversion en tableau numpy pour extraction rapide

    for idx, seg in enumerate(segments_voix):
        chrono.avancement = f"[{idx + 1}/{total_blocs}]"
        start_sample = int(seg["start"] * sample_rate)
        end_sample = int(seg["end"] * sample_rate)
        audio_chunk = waveform_np[start_sample:end_sample]
        
        # On ignore les bruits ou segments de moins de 0.5 seconde
        if len(audio_chunk) < int(0.5 * sample_rate):
            continue

        # Si l'utilisateur a choisi 'fr' ou 'en' dans le menu, on l'applique.
        # Si laissé vide (None), Whisper va auto-détecter la langue du MORCEAU uniquement.
        res = mlx_whisper.transcribe(
            audio_chunk, 
            path_or_hf_repo=modele, 
            language=langue,
            initial_prompt=contexte
        )
        
        # Ajustement des timestamps locaux du morceau vers le timestamp global du fichier
        for w_seg in res["segments"]:
            final_segments.append({
                "start": seg["start"] + w_seg["start"],
                "end": seg["start"] + w_seg["end"],
                "speaker": seg["speaker"],
                "text": w_seg["text"]
            })

    chrono.stop()
    sauvegarder_etat(final_segments, f"{nom_base}_2_VOIX.txt")
    print(f"-> ✔ Transcription par bloc terminée en {formater_duree(time.time() - t2)}")

    # --- ÉTAPE 3 : FUSION FINALE ---
    print("\nÉtape 3/3 : Fusion et mise en page finale...")
    t3 = time.time()
    sauvegarder_etat(final_segments, f"{nom_base}_3_FINAL.txt", regroupement=True)
    print(f"-> ✔ Fichier final sauvegardé en {formater_duree(time.time() - t3)}")

    print("\n" + "="*60)
    print(f"🎉 OPÉRATION RÉUSSIE en {formater_duree(time.time() - debut_global)}")
    print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fichier")
    args = parser.parse_args()
    
    if os.path.exists(args.fichier):
        # --- MENU 1 : LANGUE ---
        print("\n" + "="*60)
        print("🌍 CHOIX DE LA LANGUE")
        print("Tapez 'fr' pour français, 'en' pour anglais.")
        print("(Laissez vide et appuyez sur Entrée pour la détection automatique ou enregistrement multi-langue)")
        langue_choisie = input("-> Langue : ").strip().lower()
        langue_choisie = langue_choisie if langue_choisie else None

        # --- MENU 2 : MODÈLE ---
        print("\n" + "="*60)
        print("🧠 CHOIX DU MODÈLE WHISPER")
        print("1. Turbo (Le plus rapide - Par défaut)")
        print("2. Large V3 (Très précis globalement)")
        print("3. Large V2 (Expert pour le français et la ponctuation)")
        choix_modele = input("-> Votre choix (1/2/3) : ").strip()
        
        if choix_modele == "2":
            modele_choisi = "mlx-community/whisper-large-v3-mlx"
        elif choix_modele == "3":
            modele_choisi = "mlx-community/whisper-large-v2-mlx"
        else:
            modele_choisi = "mlx-community/whisper-large-v3-turbo"

        contexte_utilisateur = None
        while True:
            print("\n" + "="*60)
            print("🧠 AIDEZ L'IA : VOCABULAIRE ET CONTEXTE (Optionnel)")
            print("Tapez vos mots ICI, OU glissez-déposez un fichier .txt dans le terminal.")
            print("(Laissez vide et appuyez sur Entrée pour ignorer)")
            
            entree = input("\n-> Contexte ou fichier : ").strip()
            
            if not entree:
                break 

            entree = entree.strip("'\"").strip()
            chemin_propre = entree.replace("\\ ", " ")
            
            texte_temp = ""
            if os.path.isfile(chemin_propre):
                try:
                    with open(chemin_propre, "r", encoding="utf-8") as f:
                        texte_temp = f.read().strip()
                    print(f"\n✅ [Fichier lu avec succès] : {len(texte_temp)} caractères trouvés.")
                except Exception as e:
                    print(f"\n❌ [Erreur] Impossible de lire le fichier : {e}")
                    continue
            else:
                # Si le fichier n'existe pas, on considère que c'est du texte tapé à la main
                texte_temp = entree
                print("\n📝 [Info] Fichier non trouvé. Entrée traitée comme du texte manuel.")
                
            # --- CALCUL DES TOKENS ---
            try:
                import tiktoken
                enc = tiktoken.get_encoding("gpt2") 
                nb_tokens = len(enc.encode(texte_temp))
            except ImportError:
                nb_tokens = int(len(texte_temp.split()) * 1.4) 
                
            print(f"📊 Analyse de votre contexte : ~{nb_tokens} tokens")
            
            # --- VÉRIFICATION DE LA LIMITE ---
            if nb_tokens > 224:
                print("⚠️ ALERTE : Vous dépassez la limite stricte de 224 tokens de Whisper !")
                print("L'IA va définitivement ignorer les mots situés à la fin de votre texte.")
                choix = input("-> Voulez-vous [C]ontinuer ainsi, ou [R]eformuler ? (C/R) : ").strip().lower()
                
                if choix == 'c':
                    contexte_utilisateur = texte_temp
                    print("[Avertissement ignoré. Lancement...]")
                    break
                else:
                    print("🔄 D'accord, on efface et on recommence !")
                    continue
            else:
                print("✅ Taille parfaite ! Whisper prendra tout en compte.")
                contexte_utilisateur = texte_temp
                break 
                
        # Lancement de la transcription
        transcrire_et_diariser(args.fichier, contexte=contexte_utilisateur, modele=modele_choisi, langue=langue_choisie)
    else:
        print("Erreur : Fichier introuvable.")