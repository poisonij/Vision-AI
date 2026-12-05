"""Subtitle-first adaptive evidence pipeline; local files only."""
import argparse,json,math,re,shutil
from pathlib import Path
from .adaptive import analyze
from .vision import run
from .timeline import build_timeline

def seconds(s):
    h,m,v=s.replace(',','.').split(':'); return int(h)*3600+int(m)*60+float(v)
def parse_srt(s):
    result=[]
    for block in re.split(r'\n\s*\n',s.strip()):
        lines=block.splitlines()
        for i,line in enumerate(lines):
            match=re.search(r'(\d\d:\d\d:\d\d[,.]\d+)\s*-->\s*(\d\d:\d\d:\d\d[,.]\d+)',line)
            if match:
                result.append(dict(start=seconds(match[1]),end=seconds(match[2]),text=' '.join(lines[i+1:])));break
    return result

def parse_sidecar(raw):
    """Read SRT or WebVTT using FFmpeg for VTT conversion (local stdin only)."""
    raw=raw.lstrip('\ufeff').replace('\r\n','\n').replace('\r','\n')
    if raw.startswith('WEBVTT'):
        import subprocess
        result=subprocess.run(['ffmpeg','-nostdin','-v','error','-f','webvtt','-i','pipe:0','-f','srt','pipe:1'],input=raw.encode(),capture_output=True,check=True,timeout=30)
        return parse_srt(result.stdout.decode('utf-8')), 'webvtt'
    return parse_srt(raw), 'srt'

def pipeline(video,out,model=None,cli='whisper-cli',threads=2,budget=30,mode='intelligent',language='auto',vad_model=None, sphinx=False, captions=None, *, balance_coverage=False):
    if not 1<=threads<=8: raise ValueError('threads must be 1–8')
    video=Path(video).resolve();out=Path(out).resolve()
    r=analyze(video,out,budget,mode,balance_coverage=balance_coverage);r['speech_status']='unavailable';r['warnings']=[]
    info=json.loads(run('ffprobe','-v','error','-show_streams','-of','json',str(video)))
    if captions is not None:
        raw=Path(captions).read_text(encoding='utf-8-sig')
        cues,fmt=parse_sidecar(raw)
        if not cues: raise ValueError('No valid sidecar subtitle cues')
        if any(not 0 <= c['start'] < c['end'] <= r['duration']+1 for c in cues): raise ValueError('Sidecar subtitle timestamps outside video')
        r['transcript']=cues; r['speech_status']='sidecar_subtitles'; r['subtitle_format']=fmt
    for stream in info['streams']:
        if r['transcript'] is not None: break
        if stream['codec_type']!='subtitle': continue
        try:
            s=run('ffmpeg','-nostdin','-v','error','-i',str(video),'-map',f"0:{stream['index']}",'-f','srt','-')
            cues=parse_srt(s)
            if cues and all(0 <= c['start'] < c['end'] <= r['duration']+1 for c in cues):
                r['transcript']=cues;r['speech_status']='embedded_subtitles';break
            if cues: r['warnings'].append('Embedded subtitle timestamps outside video.')
        except Exception: r['warnings'].append('Subtitle stream could not be converted.')
    if r['transcript'] is None and (out/'audio.wav').exists() and model:
        if not Path(model).is_file() or not shutil.which(cli): r['warnings'].append('Local Whisper executable or model missing.')
        else:
            try:
                vad_args=[]
                if vad_model:
                    if not Path(vad_model).is_file(): raise ValueError('VAD model missing')
                    vad_args=['--vad','--vad-model',str(Path(vad_model).resolve())]
                run(cli,*vad_args,'-m',str(Path(model).resolve()),'-f',str(out/'audio.wav'),'-t',str(threads),'-l',language,'-ng','-osrt','-of',str(out/'speech'),timeout=1800)
                cues=parse_srt((out/'speech.srt').read_text())
                if cues: r['transcript']=cues;r['speech_status']='whisper_cpu'
                else: r['warnings'].append('Whisper returned no speech.')
            except Exception as e: r['warnings'].append('Speech recognition failed: '+type(e).__name__)
    if sphinx and r['transcript'] is None and (out/'audio.wav').exists() and language in ('auto','en'):
        try:
            from .sphinx_backend import recognize
            cues=recognize(out/'audio.wav',r['duration'])
            if cues: r['transcript']=cues;r['speech_status']='pocketsphinx_cpu';r['warnings'].append('Low-accuracy English baseline; timestamps are emission times, not utterance boundaries.')
            else: r['warnings'].append('PocketSphinx returned no speech.')
        except Exception as e: r['warnings'].append('PocketSphinx failed: '+type(e).__name__)
    if not (out/'audio.wav').exists() and r['transcript'] is None: r['speech_status']='no_audio'
    r['limitations']='No semantic AI executed. The motion scan is a low-resolution event cue, not action recognition; subtle actions may be missed. Subtitles are not verified against audio.'
    video_stream = next(stream for stream in info['streams'] if stream['codec_type'] == 'video')
    audio_stream = next((stream for stream in info['streams'] if stream['codec_type'] == 'audio'), {})
    def start_time(stream):
        try:
            return float(stream.get('start_time', 0))
        except (ValueError, TypeError):
            return 0.0
    audio_offset = start_time(audio_stream) - start_time(video_stream)
    if not math.isfinite(audio_offset):
        audio_offset = 0.0
    r['timeline'] = build_timeline(r, out, audio_offset)
    speech = [event for event in r['timeline']['events'] if event['type'] == 'speech']
    for frame in r['frames']:
        timestamp = frame['timestamp']
        frame['nearby_speech'] = [
            event['text'] for event in speech
            if (event['start'] if event['start'] is not None else event['end']) <= timestamp + 2
            and event['end'] >= timestamp - 2
        ]
    (out/'evidence.json').write_text(json.dumps(r,indent=2),encoding='utf-8');return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('output');p.add_argument('--model');p.add_argument('--vad-model');p.add_argument('--cli',default='whisper-cli');p.add_argument('--threads',type=int,default=2);p.add_argument('--budget',type=int,default=30);p.add_argument('--mode',default='intelligent');p.add_argument('--language',default='auto');a=p.parse_args();print(json.dumps(pipeline(a.video,a.output,a.model,a.cli,a.threads,a.budget,a.mode,a.language,a.vad_model),indent=2))
