"""Optional offline English baseline using FFmpeg's PocketSphinx filter."""
import re
from pathlib import Path
from .vision import run
ROOT=Path('/usr/share/pocketsphinx/model/en-us')
def recognize(audio, duration):
    paths=[ROOT/'en-us',ROOT/'cmudict-en-us.dict',ROOT/'en-us.lm.bin']
    if not all(p.exists() for p in paths): raise RuntimeError('PocketSphinx models missing')
    filt=f'aresample=16000,apad=pad_dur=2,asr=hmm={paths[0]}:dict={paths[1]}:lm={paths[2]},ametadata=mode=print:file=-'
    raw=run('ffmpeg','-nostdin','-v','error','-i',str(audio),'-af',filt,'-f','null','-',timeout=1800)
    cues=[]
    for m in re.finditer(r'pts_time:([\d.]+)\s*\n(?:lavfi\.asr\.text=)([^\n]+)',raw):
        end=min(duration,float(m[1])); cues.append({'start':None,'end':end,'text':m[2].strip(),'timestamp_precision':'recognition emission only'})
    return cues
