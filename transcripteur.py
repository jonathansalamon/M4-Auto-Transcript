import os
import time
import threading
import sys
import argparse
import mlx_whisper
import torch
import pandas as pd
from whisperx.diarize import DiarizationPipeline

# --- CONFIGURATION M4 PRO ---
MODELE_WHISPER = "mlx-community/whisper-large-v3-turbo" 
LANGUE_FICHIER = "fr" 
# -----------------------------

class Chronometre:
    def __init__(self, message):
        self.message = message
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run)

    def _run(self):
        start = time.time()
        while not self.stop_event.is_set():
            elapsed = int(time.time() - start)
            mins, secs = divmod(elapsed, 60)
            sys.stdout.write(f"\r{self.message} [Temps écoulé : {mins:02d}m {secs:02d}s] ...")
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
    """Sauvegarde les segments. Regroupe si demandé (pour le fichier final)."""
    if not segments: return
    
    data_to_save = segments
    if regroupement:
        data_to_save = []
        current = segments[0].copy()
        for i in range(1, len(segments)):
            nxt = segments[i]
            if nxt.get('speaker') == current.get('speaker'):
                current['end'] = nxt['end']
                current['text'] = current['text'].strip() + " " + nxt['text'].strip()
            else:
                data_to_save.append(current)
                current = nxt.copy()
        data_to_save.append(current)

    with open(chemin, "w", encoding="utf-8") as f:
        for s in data_to_save:
            f.write(f"[{formater_temps(s['start'])} - {formater_temps(s['end'])}] {s.get('speaker', 'En attente...')} :\n{s['text'].strip()}\n\n")

def fusionner(whisper_segments, diarize_output):
    segments_voix = []
    try:
        if isinstance(diarize_output, pd.DataFrame):
            segments_voix = diarize_output.to_dict('records')
        elif hasattr(diarize_output, 'rows'):
            segments_voix = [dict(row._asdict()) if hasattr(row, '_asdict') else row for row in diarize_output.rows]
        else:
            segments_voix = list(diarize_output)
    except: pass

    if not segments_voix: return whisper_segments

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

def transcrire_et_diariser(fichier, contexte=None):
    debut_global = time.time()
    nom_base = fichier.rsplit('.', 1)[0]
    
    print(f"\n🚀 ANALYSE DE L'ENREGISTREMENT - Fichier : - {os.path.basename(fichier)}\n" + "="*60)

    # --- ÉTAPE 1 : TRANSCRIPTION ---
    print("Étape 1/3 : Transcription (GPU MLX)...")
    t1 = time.time()
    chrono = Chronometre("-> Traitement GPU")
    chrono.start()
    res = mlx_whisper.transcribe(
        fichier, 
        path_or_hf_repo=MODELE_WHISPER, 
        language=LANGUE_FICHIER,
        initial_prompt=contexte
    )
    chrono.stop()
    sauvegarder_etat(res["segments"], f"{nom_base}_1_BRUT.txt")
    print(f"-> ✔ Sauvegardé en {formater_duree(time.time() - t1)}")

    # --- ÉTAPE 2 : DIARISATION ---
    print("\nÉtape 2/3 : Identification des voix (MPS)...")
    t2 = time.time()
    chrono = Chronometre("-> Analyse avec MPS")
    chrono.start()
    pipeline = DiarizationPipeline(device="mps")
    import whisperx
    audio = whisperx.load_audio(fichier)
    diarize_out = pipeline(audio)
    chrono.stop()
    # On sauvegarde une version intermédiaire synchronisée mais non-groupée
    temp_segments = fusionner(res["segments"].copy(), diarize_out)
    sauvegarder_etat(temp_segments, f"{nom_base}_2_VOIX.txt")
    print(f"-> ✔ Sauvegardé en {formater_duree(time.time() - t2)}")

    # --- ÉTAPE 3 : FUSION FINALE ---
    print("\nÉtape 3/3 : Fusion et mise en page...")
    t3 = time.time()
    final = fusionner(res["segments"], diarize_out)
    sauvegarder_etat(final, f"{nom_base}_3_FINAL.txt", regroupement=True)
    print(f"-> ✔ Sauvegardé en {formater_duree(time.time() - t3)}")

    print("\n" + "="*60)
    print(f"🎉 OPÉRATION RÉUSSIE en {formater_duree(time.time() - debut_global)}")
    print("="*60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fichier")
    args = parser.parse_args()
    
    if os.path.exists(args.fichier):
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
        transcrire_et_diariser(args.fichier, contexte=contexte_utilisateur)
    else:
        print("Erreur : Fichier introuvable.")