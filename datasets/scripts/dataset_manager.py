"""
This module contains the load functions for creating the dataset excel for each dataset,
after parsing it to be usable for the ToneAI model. Then combines all the datasets and 
exports it to the `./datasets/categories` directory.

Attributes:
    - FILES_PATH: Directory to where the dataset files are located.

"""

import os, re
# from dataset_loader import dataset_loader
# from combine_datasets import combine_datasets
from dataset_builder import dataset_loader, combine_datasets
import pathlib
from pathlib import Path

FILES_PATH = os.path.abspath(os.path.join(os.getcwd(), os.pardir, "files"))

def parse_file(file_abspath:str, pat:re.Pattern) -> re.Match:
    """Parses a file and returns the match"""
    fname = os.path.basename(file_abspath)
    m = pat.match(fname)
    if not m:
        print(f"FILE NOT PARSABLE: {fname}")
    return m

# CREMA-D
def load_cremad_dataset():
    """Map + Generate CREMA-D Dataset Excel File
    
    Maps the CREMA-D dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/cremad.xlsx
    
    Note:
        Dataset Notes:
            CREMA-D filename: The Actor id is a 4 digit number at the start of the file. Each
            subsequent identifier is separated by an underscore (_).
            Based on CREMA-D Dataset documentation (https://github.com/CheyneyComputerScience/CREMA-D)
        
        Usable Emotions → These Emotions (#! is not usable):
            Neutral = Neutral

            Joy = Joy (Low)
            Trust = Trust (Low)
            Fear = Fear (Low)
            Surprise = Surprise (Low)
            Sad = Sad (Low)
            Disgust = Disgust (Low)
            Anger = Anger (Low)
            Anticipation = Anticipation (Low)

            Ecstasy = Joy (Medium)
            Admiration = Trust (Medium)
            Terror = Fear (Medium)
            Amazement = Disgust (Medium)
            Grief = Surprise (Medium)
            Loathing = Sad (Medium)
            Rage = Anger (Medium)
            Vigilance = Anticipation (Medium)

            Serenity = Joy (High)
            Acceptance = Trust  (High)
            Apprehension = Fear (High)
            Distraction = Surprise (High)
            Pensiveness = Sad (High)
            Boredom = Disgust (High)
            Annoyance = Anger (High)
            Interest = Anticipation (High)
    
    """
    emotion_mapper = {
        'HAP': 'Joy',
        'FEA': 'Fear',
        'SAD': 'Sadness',
        'DIS': 'Disgust',
        'ANG': 'Anger',
        'NEU': 'Neutral',
    }
    
    intensity_mapper = {'LO': 'I1', 'MD': 'I2', 'XX':'I2', 'X':'I2', 'HI': 'I3'}
    
    CREMAD_PAT = re.compile(r'^(?P<actor>\d{4})_(?P<sent>[A-Z]{3})_(?P<emo>[A-Z]{3})_(?P<inten>[A-Z]{1,2})\.(?:wav|mp3|flv)$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, CREMAD_PAT)
        emo = m.group('emo').upper()
        inten = m.group('inten').upper()
        if emo == 'NEU':
            return {"found_emotion": emo, "found_intensity": "INEUTRAL"}
        return {"found_emotion": emo, "found_intensity": inten}

    dataset_loader("CREMA-D", emotion_mapper, intensity_mapper, path_resolver)

# EmoGator
def load_emogator_dataset():
    """Map + Generate EmoGator Dataset Excel File

    Maps the EmoGator dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/emogator.xlsx
    
    Note:
        Dataset Notes:
            EmoGator filename: NNNNNN-EE-I.mp3 (id-emotion-intensity)
            EE codes (01-30) map to different emotions
            Mapping EmoGator emotions to standard 8 emotion categories (consistent with CREMA-D)
            Based on EmoGator Dataset documentation (https://github.com/fredbuhl/EmoGator)
            01-05: Anger, 06-10: Disgust, 11-15: Fear, 16-20: Joy, 21-25: Neutral, 26-30: Sadness
        
        Usable Emotions → These Emotions (#! is not usable):
            Admiration (Trust, I3) = Adoration                  (emo id: 01)(toneai map: Trust)
            Joy (Joy, I2) = Amusement                           (emo id: 02)(toneai map: Joy)
            Anger (Anger, I2) = Anger                           (emo id: 03)(toneai map: Anger)
            Amazement (Surprise, I3) = Awe                      (emo id: 04)(toneai map: Surprise)
            #! Surprise/Anticipation = Confusion                (emo id: 05)(toneai map: None)
            #! Contempt = Contempt (anger/disgust)              (emo id: 06)(toneai map: None)
            Acceptance (Trust, I1) = Contentment                (emo id: 07)(toneai map: Trust)
            #! Anticipation/Interest = Desire                   (emo id: 08)(toneai map: None)
            #! Disapproval  = Disappointment (sadness/surprise) (emo id: 09)(toneai map: None)
            Disgust (Disgust, I1) = Disgust                     (emo id: 10)(toneai map: Disgust)
            Apprehension (Fear, I1) = Distress                  (emo id: 11)(toneai map: Fear)
            Ecstasy (Joy, I3) = Ecstasy                         (emo id: 12)(toneai map: Joy)
            Joy/Ecstasy (Joy, I1) = Elation                     (emo id: 13)(toneai map: Joy)
            #! Fear/Disgust = Embarrassment                     (emo id: 14)(toneai map: None)
            Fear (Fear, I2) = Fear                              (emo id: 15)(toneai map: Fear)
            Grief (Sad, I3) = Guilt                             (emo id: 16)(toneai map: Sad)
            Interest (Anticipation, I2) = Interest              (emo id: 17)(toneai map: Anticipation)
            Neutral (Neutral, INeutral) = Neutral               (emo id: 18)(toneai map: Neutral)
            Terror (Fear, I3) = Pain                            (emo id: 19)(toneai map: Fear)
            #! Aggressiveness = Pride (annoyance/boredom)       (emo id: 20)(toneai map: None)
            Anticipation (Anticipation, I2) = Realization       (emo id: 21)(toneai map: Anticipation)
            #! Joy/Trust = Relief (trust/joy)                   (emo id: 22)(toneai map: None)
            #! Love = Romantic Love (ecstasy/admiration),       (emo id: 23)(toneai map: None)
            Sad (Sadness, I2) = Sadness                         (emo id: 24)(toneai map: Sadness)
            Serenity (Joy, I1) = Serenity                       (emo id: 25)(toneai map: Joy)
            #! Remorse = Shame (loathing/grief)                 (emo id: 26)(toneai map: None)
            Surprise (Negative, I2) = Surprise                  (emo id: 27)(toneai map: Surprise)
            Surprise (Negative, I2) = Surprise                  (emo id: 28)(toneai map: Surprise)
            Acceptance (Trust, I1) = Sympathy                   (emo id: 29)(toneai map: Trust)
            Joy (Joy, I3) = Triumph                             (emo id: 30)(toneai map: Joy)
        
        Inensity will not be manually mapped for this set...we are using the author's original intensity marker and mapping that instead.
    
    """
    emotion_mapper = {
        # Neutral
        '18': 'Neutral',
        # Joy
        '02': 'Joy', '12': 'Joy', '13': 'Joy', '25': 'Joy', '30': 'Joy',
        # Trust
        '01': 'Trust', '07': 'Trust', '29': 'Trust',
        # Fear
        '11': 'Fear', '15': 'Fear', '19': 'Fear',
        # Surprise
        '04': 'Surprise', '27': 'Surprise', '28': 'Surprise',
        # Sad
        '16': 'Sadness', '24': 'Sadness',
        # Disgust
        '10': 'Disgust',
        # Anger
        '03': 'Anger',
        # Anticipation
        '17': 'Anticipation', '21': 'Anticipation',
        # Skip
        '05': None, '06': None, '08': None, '09': None, '14': None, 
        '20': None, '22': None, '23': None, '26': None,
    }
    
    # intensity_mapper = {'1': 'I1', '2': 'I2', '3': 'I3'} # using instance as reference
    intensity_mapper = {
        '18': 'INeutral', 
        '07': 'I1', '07': 'I1', '10': 'I1', '11': 'I1', '13': 'I1', '25': 'I1', '29': 'I1', 
        '02': 'I2', '03': 'I2', '15': 'I2', '17': 'I2', '21': 'I2', '24': 'I2', '27': 'I2', '28': 'I2', 
        '01': 'I3', '04': 'I3', '12': 'I3', '16': 'I3', '19': 'I3', '30': 'I3'
        } # using Tone AI mapping as reference
    
    # EMOGATOR_PAT = re.compile(r'^(?P<id>\d{6})-(?P<emo>\d{2})-(?P<inten>\d)\.wav$', re.I)  # using instance as reference
    EMOGATOR_PAT = re.compile(r'^(?P<id>\d{6})-(?P<emo>\d{2})-(?P<inten>\d)\.wav$', re.I) # using Tone AI mapping as reference
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, EMOGATOR_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('emo')}
    
    dataset_loader("EmoGator", emotion_mapper, intensity_mapper, path_resolver)

# JL Corpus
def load_jlcorpus_dataset():
    """Map + Generate JL Corpus Dataset Excel File

    Maps the JL Corpus dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/jlcorpus.xlsx
    
    Note:
        Dataset Notes:
            JL Corpus filename: {sex}{speaker id}-{emotion name}-{sentence id}_{session id}.wav
            Based on JL Corpus Dataset documentation (https://www.kaggle.com/datasets/tli725/jl-corpus)
            Mapping JL Corpus emotions to standard 8 emotion categories (from modified Plutchik emotion graph (primary emotions only))
            
        Usable Emotions → These Emotions (#! is not usable):
            1.  Happiness                 = Joy                      = [Joy, I2]
            2.  Sadness                   = Sad                      = [Sad, I2]
            3.  Anger                     = Anger                    = [Anger, I2]
            4.  Neutral                   = Neutral                  = [Neutral, Neutral]
            5.  Excitement                = Vigilance                = [Anticipation, I3]
            #! 6. Questions/Interrogative = Interest                 = [Anticipation, I1] 
                DOESN'T EXIST VERY NICE OF THE AUTHORS OF THIS DATABASE TO TALK ABOUT IT BUT NOT 
                INCLUDE IT >:( 
            7.  Apologetic                = Pensiveness              = [Sad, I1]
            8.  Encouragement/Reassuring  = Admiration               = [Trust, I3]
            9.  Concerned                 = Apprehension             = [Fear, I1]
            10. Assertive                 = Acceptance               = [Trust, I1]
            11. Anxiety                   = Fear                     = [Fear, I2]
    
    """
    emotion_mapper = {
        # Neutral
        'neutral': 'Neutral',
        # Joy
        'happy': 'Joy', 
        # Trust
        'encouraging': 'Trust', 'assertive': 'Trust',
        # Fear
        'anxious': 'Fear', 'concerned': 'Fear',
        # Sad
        'sad': 'Sadness', 'apologetic': 'Sadness',
        # Anger
        'angry': 'Anger',
        # Anticipation
        'excited': 'Anticipation',
    }
    
    intensity_mapper = {
        # Neutral
        'neutral': 'INeutral',
        # Intensity 1
        'apologetic': 'I1', 'concerned': 'I1', 'apologetic': 'I1', 'assertive': 'I1',
        # Intensity 2
        'happy':'I2', 'sad':'I2', 'angry':'I2', 'anxious':'I2',
        # Intensity 3
        'excited':'I3', 'encouraging':'I3',
    }
    
    JLCORPUS_PAT = re.compile(
    r'^(?P<sex>female|male)(?P<speaker_id>\d+)_'   # female1 / male2
    r'(?P<emo>[a-z]+)_'                            # concerned / assertive / etc
    r'(?P<sent_id>\d+[a-z])_'                      # 13a / 7b  (digits + letter)
    r'(?P<take>\d+)\.wav$',                        # 1 (take/session)
    re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, JLCORPUS_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('emo')}
    dataset_loader("JL Corpus", emotion_mapper, intensity_mapper, path_resolver)

# RAVDESS
def load_ravdess_dataset():
    """Map + Generate RAVDESS Dataset Excel File
    
    Maps the RAVDESS dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/ravdess.xlsx
    
    Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
    
    Note:
        Dataset Notes:
            RAVDESS Emotional speech audio filename setup:
                • Modality (01 = full-AV, 02 = video-only, 03 = audio-only).
                • Vocal channel (01 = speech, 02 = song).
                • Emotion (01 = neutral, 02 = calm, 03 = happy, 04 = sad, 05 = angry, 06 = fearful, 07 = disgust, 08 = surprised).
                • Emotional intensity (01 = normal, 02 = strong). NOTE: There is no strong intensity for the 'neutral' emotion.
                • Statement (01 = "Kids are talking by the door", 02 = "Dogs are sitting by the door").
                • Repetition (01 = 1st repetition, 02 = 2nd repetition).
            subsequent identifier is separated by an dash (-).
            Based on RAVDESS Emotional speech audio Dataset documentation (https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)
        
        Usable Emotions → These Emotions (#! is not usable):
            Neutral = (01 = neutral)
            Trust = (02 = calm)
            Joy = (03 = happy)
            Sadness = (04 = sad)
            Anger = (05 = angry)
            Fear = (06 = fearful)
            Disgust = (07 = disgust)
            Surprise = (08 = surprised)
        Usable Intensity → These Intensities (#! is not usable):
            I2 = (01 = normal)
            I3 = (02 = strong)
            INeutral = (01 & 02 = if emotion is (01 = neutral))
    """
    emotion_mapper = {
        # Neutral
        '01': 'Neutral',
        # Joy
        '03': 'Joy',
        # Trust
        '02': 'Trust',
        # Fear
        '06': 'Fear',
        # Surprise
        '08': 'Surprise',
        # Sad
        '04': 'Sadness',
        # Disgust
        '07': 'Disgust',
        # Anger
        '05': 'Anger',
        # Anticipation
        #! None
        # Skip
        #! None
    }

    intensity_mapper = {'01': 'I2', '02': 'I3'}
    
    RAVDESS_PAT = re.compile(r'^(?P<modality>\d{2})-(?P<voice_channel>\d{2})-(?P<emo>\d{2})-(?P<inten>\d{2})-(?P<statement>\d{2})-(?P<repetition>\d{2})-(?P<actor_id>\d{2})\.(?:wav)$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, RAVDESS_PAT)
        if m.group('emo') == '01':
            return {"found_emotion": "Neutral", "found_intensity": "INeutral"}
        return {"found_emotion": m.group('emo').upper(), "found_intensity": m.group('inten').upper()}
    
    dataset_loader("RAVDESS", emotion_mapper, intensity_mapper, path_resolver)

# SAVEE
def load_savee_dataset():
    """Map + Generate SAVEE Dataset Excel File
    
    Maps the SAVEE dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/savee.xlsx
        
    Note:
        Dataset Notes:
            SAVEE Emotional speech audio filename setup:
                • Actor ID: Four native English male speakers (identified as DC, JE, JK, KL).
                • Emotion: anger (a), disgust (d), fear (f), happiness (h), sadness (sa), surprise (su), and neutral (n)
                • Sentence #: 1-15
            subsequent identifier is separated by an dash (-).
            Based on SAVEE Emotional speech audio Dataset documentation (https://www.kaggle.com/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee)
        
        Usable Emotions → These Emotions (#! is not usable):
            Neutral = (n)
            Joy = (h)
            Sadness = (sa)
            Anger = (a)
            Fear = (f)
            Disgust = (d)
            Surprise = (su)
        Usable Intensity → These Intensities (#! is not usable):
            not disclosed so not usable...
    """
    emotion_mapper = {
        # Neutral
        'n': 'Neutral',
        # Joy
        'h': 'Joy',
        # Trust
        #! None
        # Fear
        'f': 'Fear',
        # Surprise
        'su': 'Surprise',
        # Sad
        'sa': 'Sadness',
        # Disgust
        'd': 'Disgust',
        # Anger
        'a': 'Anger',
        # Anticipation
        #! None
        # Skip
        #! None
    }
    
    intensity_mapper = {'n': 'INeutral'}
    
    SAVEE_PAT = re.compile(r'^(?P<id>[A-Z]{2})_(?P<emo>[a-z]{1,2})(?P<sentence_num>\d{2})\.(?:wav)$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, SAVEE_PAT)
        return {"found_emotion": m.group('emo'),  "found_intensity": m.group('emo') if m.group('emo') == 'n' else None}
    
    
    dataset_loader("SAVEE", emotion_mapper, intensity_mapper, path_resolver)

# TESS
def load_tess_dataset():
    """Map + Generate TESS Dataset Excel File
    
    Maps the TESS dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/tess.xlsx
        
    Note:
        Dataset Notes:
            TESS Emotional speech audio filename setup:
                • Actor ID
                • Emotion: anger (angry), disgust, fear, happiness (happy), pleasant surprise (ps), sadness (sad), and neutral
            subsequent identifier is separated by an dash (-).
            Based on TESS Emotional speech audio Dataset documentation (https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess/data)
        
        Usable Emotions → These Emotions (#! is not usable):
            Neutral = (neutral)
            Joy = (happy)
            Sadness = (sad)
            Anger = (angry)
            Fear = (fear)
            Disgust = (disgust)
            Surprise = (pleasant surprise (ps))
        Usable Intensity → These Intensities (#! is not usable):
            not disclosed so not usable...
    """
    emotion_mapper = {
        # Neutral
        'neutral': 'Neutral',
        # Joy
        'happy': 'Joy',
        # Trust
        #! None 
        # Fear
        'fear': 'Fear',
        # Surprise
        'ps': 'Surprise',
        # Sad
        'sad': 'Sadness',
        # Disgust
        'disgust': 'Disgust',
        # Anger
        'angry': 'Anger',
        # Anticipation
        #! None
        # Skip
        #! None
    }
    
    intensity_mapper = {'neutral': 'INeutral'}
    
    TESS_PAT = re.compile(r'^(?P<speaker>OA|OAF|YAF)_(?P<word>[A-Za-z]+)_(?P<emo>angry|disgust|fear|happy|neutral|sad|ps)\.(?:wav)$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, TESS_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('emo') if m.group('emo') == 'neutral' else None}
    
    dataset_loader("TESS", emotion_mapper, intensity_mapper, path_resolver)

# MELD
def load_meld_dataset():
    """Map + Generate MELD Dataset Excel File
    
    Maps the MELD dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/meld.xlsx
        
    Note:
        Dataset Notes:
            MELD Emotional speech audio filename setup:
                • Based on CSV files
            Based on MELD: Emotion Recognition Dataset documentation:
                • https://affective-meld.github.io/
                • https://github.com/declare-lab/MELD
        
        Usable Emotions → These Emotions (#! is not usable):
            Neutral = neutral
            Joy = joy
            Sadness = sadness
            Anger = anger
            Fear = fear
            Disgust = disgust
            Surprise = surprise
        Usable Intensity → These Intensities (#! is not usable):
            not disclosed so not usable...
    """
    emotion_mapper = {
        # Neutral
        'neutral': 'Neutral',
        # Joy
        'joy': 'Joy',
        # Trust
        #! None 
        # Fear
        'fear': 'Fear',
        # Surprise
        'surprise': 'Surprise',
        # Sad
        'sadness': 'Sadness',
        # Disgust
        'disgust': 'Disgust',
        # Anger
        'anger': 'Anger',
        # Anticipation
        #! None
        # Skip
        #! None
    }
    
    def _pick_col(cols, wanted):
        norm = {c.strip().lower(): c for c in cols}
        for w in wanted:
            k = w.strip().lower()
            if k in norm:
                return norm[k]
        return None

    def custom_loader(data_dir: pathlib.Path, dataset_name: str):
        import pandas as pd

        rows = []
        rid = 0

        # support both test/, dev/, and train/ subfolders
        split_order = ["train", "dev", "test"]
        split_dirs = []
        for s in split_order:
            p = data_dir / s
            if p.is_dir():
                split_dirs.append(((s), p))

        if not split_dirs:
            raise FileNotFoundError(f"[MELD] No split folders found under: {data_dir}")

        for split_name, split_path in split_dirs:
            csv_files = sorted([p for p in split_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv"])
            for csv_path in csv_files:
                df = pd.read_csv(csv_path)
                df.columns = [c.strip() for c in df.columns]

                emo_col = _pick_col(df.columns, ["Emotion"])
                did_col = _pick_col(df.columns, ["Dialogue_ID", "Dialogue ID", "Old_Dialogue_ID"])
                uid_col = _pick_col(df.columns, ["Utterance_ID", "Utterance ID", "Old_Utterance_ID"])
                file_col = _pick_col(df.columns, ["File", "Filename", "Audio", "AudioFile", "audio_path", "path"])

                if emo_col is None:
                    print(f"[MELD] Skipping {csv_path} (no Emotion column found).")
                    continue

                for _, r in df.iterrows():
                    raw_emo = str(r[emo_col]).strip().lower()
                    tone_emo = emotion_mapper.get(raw_emo)
                    if tone_emo is None:
                        continue

                    # Determine file relpath
                    rel_file = None
                    if file_col is not None and str(r[file_col]).strip():
                        rel_file = str(r[file_col]).strip().replace("\\", "/")
                        if "/" not in rel_file:
                            rel_file = f"{split_name}/{rel_file}"
                    else:
                        if did_col is None or uid_col is None:
                            continue
                        did = int(r[did_col])
                        uid = int(r[uid_col])
                        # default to .wav; change if your MELD audio is .mp3
                        rel_file = f"{split_name}/dia{did}_utt{uid}.wav"

                    row = {
                        "Id": rid,
                        "Dataset": dataset_name,
                        "File": rel_file,
                        tone_emo: 1,
                    }
                    if tone_emo == 'Neutral':
                        row['INeutral'] = 1
                    rows.append(row)
                    rid += 1

        return rows

    dataset_loader("MELD", emotion_mapper, None, file_parse_func=None, custom_loader=custom_loader)

# VIVAE
def load_vivae_dataset():
    """Map + Generate VIVAE Dataset Excel File
    
    Maps the VIVAE dataset to a ToneAI acceptable dataset partition. 
    Writes the output to ./datasets/categories/vivae.xlsx
        
    Note:
        Dataset Notes:
            VIVAE Emotional speech audio filename setup:
                • Speaker ID
                • Emotion: From these (achievement, anger, fear, pain, pleasure, and surprise)
                • Intensity: From these (low, moderate, strong, peak)
                • Item ID
            subsequent identifier is separated by an dash (_).
            Based on VIVAE Dataset documentation (https://zenodo.org/records/4066235)
        
        Usable Emotions → These Emotions (#! is not usable):
            Serenity (Joy, I1) = pleasure                       (toneai map: Serenity)
            Joy (Joy, I2) = achievement                         (toneai map: Joy)
            Anger (Anger, I2) = anger                           (toneai map: Anger)
            Fear (Fear, I2) = fear                              (toneai map: Fear)
            Terror (Fear, I3) = pain                            (toneai map: Fear)
            Surprise (Surprise, I2) = surprise                  (toneai map: Surprise)
        Usable Intensity → These Intensities (#! is not usable):
            INeutral = moderate
            I1 = low
            I2 = strong
            I3 = peak
    """
    emotion_mapper = {
        # Neutral
        #! None
        # Joy
        'pleasure': 'Joy', 'achievement': 'Joy',
        # Trust
        #! None 
        # Fear
        'fear': 'Fear', 'pain': 'Fear',
        # Surprise
        'surprise': 'Surprise',
        # Sad
        #! None
        # Disgust
        #! None
        # Anger
        'anger': 'Anger',
        # Anticipation
        #! None
        # Skip
        #! None
    }
    intensity_mapper = {
        # INeutral
        'moderate': 'INeutral',
        # I1
        'low': 'I1',
        # I2
        'strong': 'I2',
        # I3
        'peak': 'I3',
    }

    
    VIVAE_PAT = re.compile(r'^(?P<speakerid>[0-z]+)_(?P<emo>achievement|anger|fear|pain|pleasure|surprise)_(?P<inten>moderate|low|strong|peak+)_(?P<itemid>[0-9]+)\.(?:wav)$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, VIVAE_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('inten')}
    
    dataset_loader("VIVAE", emotion_mapper, intensity_mapper, path_resolver)

# DATASET COMBINE FUNCTION
def call_combine_datasets(disunion: set = None, out_name:str = None, out_dir:str = None):
    """The function for calling all the datasets setup in this manager"""
    complete_list = ['CREMA-D', 'EmoGator', 'JL Corpus', 'RAVDESS', 'SAVEE', 'TESS', 'MELD', 'VIVAE']
    
    if disunion:
        union = [dataset for dataset in complete_list if dataset not in disunion]    
    else:
        union = complete_list
    
    if out_name:
        out_name = f'{out_name}.xlsx'
        combine_datasets(union, out_name, out_dir)
    else:
        combine_datasets(union)
    print(f'combined:\n   {union}')
