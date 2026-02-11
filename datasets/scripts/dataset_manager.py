import os, re
from dataset_loader import dataset_loader
from combine_datasets import combine_datasets

FILES_PATH = os.path.abspath(os.path.join(os.getcwd(), os.pardir, "files"))

def parse_file(file_abspath:str, pat:re.Pattern):
    fname = os.path.basename(file_abspath)
    m = pat.match(fname)
    if not m:
        print(f"FILE NOT PARSABLE: {fname}")
    return m


# CREMA-D
def load_cremad_dataset():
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
    # EmoGator filename: NNNNNN-EE-I.mp3 (id-emotion-intensity)
    # EE codes (01-30) map to different emotions
    # Mapping EmoGator emotions to standard 8 emotion categories (consistent with CREMA-D)
    # Based on EmoGator Dataset documentation:
    # 01-05: Anger, 06-10: Disgust, 11-15: Fear, 16-20: Joy, 21-25: Neutral, 26-30: Sadness

    # ['Adoration', 'Amusement', 'Anger', 'Awe', 'Confusion', 'Contempt', 'Contentment', 'Desire', 'Disappointment', 'Disgust', 'Distress', 'Ecstasy', 'Elation', 'Embarrassment', 'Fear', 'Guilt', 'Interest', 'Neutral', 'Pain', 'Pride', 'Realization', 'Relief', 'Romantic Love', 'Sadness', 'Serenity', 'Shame', 'Surprise (Negative)', 'Surprise (Positive)', 'Sympathy', 'Triumph']
    #  01: {Ecstasy = [Joy, i3]} = Adoration
    #  02: {Joy = [Joy, i2]} = Amusement
    #  03: {Anger = [Anger, i2]} = Anger
    #! 04: Submissive = Awe (surprise/fear)
    #! 05: Surprise/Anticipation = Confusion
    #! 06: Contempt = Contempt (anger/disgust)
    #  07: {Acceptance = [Trust, i1]} = Contentment
    #! 08: Anticipation/Interest = Desire
    #! 09: Disapproval  = Disappointment (sadness/surprise)
    #  10: {Disgust = [Disgust, i2]} = Disgust
    #  11: {Apprehension = [Fear, i1]} = Distress
    #  12: {Ecstasy = [Joy, i3]} = Ecstasy
    #! 13: Joy/Ecstasy (4th layer blend) = Elation
    #! 14: Fear/Disgust = Embarrassment
    #  15: {Fear = [Fear, i2]} = Fear
    #  16: {Grief = [Sad, i3]} = Guilt
    #  17: {Interest = [Anticipation, i1]} = Interest
    #  18: {Neutral = [Neutral, i2]} = Neutral
    #  19: {Terror = [Fear, i3]} = Pain
    #! 20: Aggressiveness = Pride (annoyance/boredom)
    #  21: {Trust = [Trust, i2]} = Realization
    #! 22: Joy/Trust = Relief
    #! 23: Love = Romantic Love (ecstasy/admiration)
    #  24: {Sad = [Sad, i2]} = Sadness
    #  25: {Serenity = [Joy, i1]} = Serenity
    #! 26: Remorse = Shame (loathing/grief)
    #  27: {Surprise = [Surprise, i2]} = Surprise (Negative)
    #  28: {Surprise = [Surprise, i2]} = Surprise (Positive)
    #! 29: Optimism = Sympathy (interest/serenity)
    #  30: {Admiration = [Trust, i3]} = Triumph
    #! Anticipation = x
    #! Amazement = x
    #! Loathing = x
    #! Rage = x
    #! Vigilance = x
    #! Distraction = x
    #! Pensiveness = x
    #! Boredom = x
    #! Annoyance = x
    emotion_mapper = {
        # Neutral
        '18': 'Neutral',
        # Joy
        '01': 'Joy', '02': 'Joy', '12': 'Joy', '25': 'Joy',
        # Trust
        '07': 'Trust', '21': 'Trust', '30': 'Trust',
        # Fear
        '11': 'Fear', '15': 'Fear', '19': 'Fear',
        # Surprise
        '27': 'Surprise', '28': 'Surprise',
        # Sad
        '16': 'Sadness', '24': 'Sadness',
        # Disgust
        '10': 'Disgust',
        # Anger
        '03': 'Anger',
        # Anticipation
        '17': 'Anticipation',
        # Skip
        '04': None, '05': None, '06': None, '08': None, '09': None, '13': None, '14': None, '20': None, '23': None, '26': None, '29': None, 
    }
    
    intensity_mapper = {'1': 'I1', '2': 'I2', '3': 'I3'}
    
    EMOGATOR_PAT = re.compile(r'^(?P<id>\d{6})-(?P<emo>\d{2})-(?P<inten>\d)\.wav$', re.I)
    
    def path_resolver(file_abspath) -> dict:
        m = parse_file(file_abspath, EMOGATOR_PAT)
        return {"found_emotion": m.group('emo'), "found_intensity": m.group('inten')}
    
    dataset_loader("EmoGator", emotion_mapper, intensity_mapper, path_resolver)

# JL Corpus
def load_jlcorpus_dataset():
    # JL Corpus filename: {sex}{speaker id}-{emotion name}-{sentence id}_{session id}.wav
    # Emotion codes (1-11) SUPPOSEDLY! Really contains (1-10) emotions.
    # Mapping JL Corpus emotions to standard 8 emotion categories (from modified Plutchik emotion graph (primary emotions only))
    # Our mapping is based on JL Corpus documentation to our emotions explained in our formal Tone AI report:
    #  1.  Happiness                 = Joy                      = [Joy, I2]
    #  2.  Sadness                   = Sad                      = [Sad, I2]
    #  3.  Anger                     = Anger                    = [Anger, I2]
    #  4.  Neutral                   = Neutral                  = [Neutral, Neutral]
    #  5.  Excitement                = Vigilance                = [Anticipation, I3]
    #! 6.  Questions/Interrogative   = Interest                 = [Anticipation, I1] DOESN'T EXIST VERY NICE OF THE AUTHORS OF THIS DATABASE TO TALK ABOUT IT BUT NOT INCLUDE IT
    #  7.  Apologetic                = Pensiveness              = [Sad, I1]
    #  8.  Encouragement/Reassuring  = Admiration               = [Trust, I3]
    #  9.  Concerned                 = Apprehension             = [Fear, I1]
    #  10. Assertive                 = Acceptance               = [Trust, I1]
    #  11. Anxiety                   = Fear                     = [Fear, I2]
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
    combine_datasets(['CREMA-D', 'EmoGator', 'JL Corpus'])