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
        return {"found_emotion": m.group('emo').upper(), "found_intensity": m.group('inten').upper()}
    
    dataset_loader("CREMA-D", emotion_mapper, intensity_mapper, path_resolver)

#? def dataset_loader(dataset_name: str, emotion_mapper: dict, intensity_mapper: dict, file_parse_func: function,):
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
            Joy/Ecstasy = Elation                               (emo id: 13)(toneai map: Joy)
            #! Fear/Disgust = Embarrassment                     (emo id: 14)(toneai map: None)
            Fear (Fear, I2) = Fear                              (emo id: 15)(toneai map: Fear)
            Grief (Sad, I3) = Guilt                             (emo id: 16)(toneai map: Sad)
            Interest (Anticipation, I2) = Interest              (emo id: 17)(toneai map: Anticipation)
            Neutral = Neutral                                   (emo id: 18)(toneai map: Neutral)
            Terror (Fear, I3) = Pain                            (emo id: 19)(toneai map: Fear)
            #! Aggressiveness = Pride (annoyance/boredom)       (emo id: 20)(toneai map: None)
            Anticipation (Anticipation, I2) = Realization       (emo id: 21)(toneai map: Anticipation)
            #! Joy/Trust = Relief (trust/joy)                   (emo id: 22)(toneai map: None)
            #! Love = Romantic Love (ecstasy/admiration),       (emo id: 23)(toneai map: None)
            Sad (Sadness, I2) = Sadness                         (emo id: 24)(toneai map: Sadness)
            Serenity (Joy, I1) = Serenity                       (emo id: 25)(toneai map: Joy)
            #! Remorse = Shame (loathing/grief)                 (emo id: 26)(toneai map: None)
            Surprise = Surprise (Negative)                      (emo id: 27)(toneai map: Surprise)
            Surprise = Surprise (Positive)                      (emo id: 28)(toneai map: Surprise)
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
    
    intensity_mapper = {'1': 'I1', '2': 'I2', '3': 'I3'}
    
    EMOGATOR_PAT = re.compile(r'^(?P<id>\d{6})-(?P<emo>\d{2})-(?P<inten>\d)\.wav$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, EMOGATOR_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('inten')}
    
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

def call_combine_datasets():
    """The function for calling all the datasets setup in this manager"""
    combine_datasets(['CREMA-D', 'EmoGator', 'JL Corpus'])