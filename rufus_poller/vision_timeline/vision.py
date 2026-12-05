"""Vision v0.1: local, timestamped evidence extraction for saved videos."""
import argparse, json, math, shutil, subprocess, sys
from pathlib import Path

def run(*args, timeout=120):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=timeout).stdout

def analyze(source, output, interval=2, max_frames=30, whisper_model=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_file(): raise ValueError('Select a local video file.')
    if not math.isfinite(interval) or interval <= 0 or not 1 <= max_frames <= 120: raise ValueError('Invalid sampling settings.')
    for tool in ('ffmpeg','ffprobe'):
        if not shutil.which(tool): raise RuntimeError(f'{tool} is required.')
    info=json.loads(run('ffprobe','-v','error','-show_streams','-show_format','-of','json',str(source)))
    if not any(s['codec_type']=='video' for s in info['streams']): raise ValueError('No video stream.')
    duration=float(info['format']['duration'])
    if not math.isfinite(duration) or not 0 < duration <= 1800: raise ValueError('Video must be between 0 and 30 minutes.')
    output.mkdir(parents=True, exist_ok=False)
    step=max(interval,duration/max_frames)
    times=[i*step for i in range(max_frames) if i*step < duration]
    result={'source':source.name,'duration_seconds':duration,'sampling_interval_seconds':step,'frames':[], 'audio':None,'transcript':None,'warnings':['Sampled frames may miss brief events. OCR may misread text. No semantic or fact-checking model has run.']}
    ocr=shutil.which('tesseract')
    if not ocr: result['warnings'].append('Tesseract unavailable; OCR skipped.')
    for i,t in enumerate(times):
        name=f'frame_{i:03d}.jpg'; path=output/name
        run('ffmpeg','-nostdin','-v','error','-ss',str(t),'-i',str(source),'-map','0:v:0','-frames:v','1','-vf','scale=960:-2','-threads','1',str(path))
        if not path.exists():
            result['warnings'].append(f'No frame decoded at {t:.2f}s.'); continue
        text=run(ocr,str(path),'stdout','--psm','11').strip() if ocr else None
        result['frames'].append({'timestamp_seconds':round(t,3),'image':name,'ocr':text})
    if any(s['codec_type']=='audio' for s in info['streams']):
        run('ffmpeg','-nostdin','-v','error','-i',str(source),'-map','0:a:0','-vn','-ac','1','-ar','16000',str(output/'audio.wav'))
        result['audio']='audio.wav'
        if whisper_model:
            from faster_whisper import WhisperModel
            model=WhisperModel(str(Path(whisper_model).resolve()),device='cpu',compute_type='int8',local_files_only=True)
            segments,_=model.transcribe(str(output/'audio.wav'),vad_filter=True)
            result['transcript']=[{'start':s.start,'end':s.end,'text':s.text.strip()} for s in segments]
        else: result['warnings'].append('Audio extracted; speech not transcribed (no local Whisper model supplied).')
    else: result['warnings'].append('No audio stream.')
    (output/'evidence.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Vision evidence report',f'Duration: {duration:.2f}s | Sample interval: {step:.2f}s','', '## Frame evidence']
    for f in result['frames']:
        lines.extend([f"### {f['timestamp_seconds']:.2f}s — {f['image']}",f['ocr'] or '(no text extracted)',''])
    lines.extend(['## Speech transcript']+[f"{s['start']:.2f}–{s['end']:.2f}s: {s['text']}" for s in (result['transcript'] or [])] or [])
    if result['transcript'] is None: lines.append('Not available.')
    lines.extend(['','## Limitations']+result['warnings'])
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('video'); p.add_argument('output'); p.add_argument('--interval',type=float,default=2); p.add_argument('--max-frames',type=int,default=30); p.add_argument('--whisper-model',help='Path to an existing local faster-whisper model; never downloads weights.')
    a=p.parse_args()
    try:
        r=analyze(a.video,a.output,a.interval,a.max_frames,a.whisper_model); print(f"Extracted {len(r['frames'])} frames. Report: {Path(a.output)/'report.md'}")
    except Exception as exc: print(f'Vision: {exc}',file=sys.stderr); return 1
    return 0
if __name__=='__main__': sys.exit(main())
