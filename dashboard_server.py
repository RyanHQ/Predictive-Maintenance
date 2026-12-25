"""Local dashboard bridge. Live inference is performed by detector.py, not the browser."""
import argparse, csv, json, math, os, subprocess, sys, threading, time, shutil, tempfile, zipfile
from collections import deque
from datetime import datetime
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

BASE=Path(__file__).resolve().parent
RECORDING_FILES=('raw_live.csv','window_scores.csv','serial_rejects.csv','run_config.json')

class Tail:
    def __init__(self,path): self.path=path; self.offset=0; self.header=None
    def read(self):
        if not self.path.exists(): return []
        with self.path.open('rb') as f:
            f.seek(self.offset); b=f.read()
        end=b.rfind(b'\n')+1
        if not end: return []
        self.offset+=end
        rows=list(csv.reader(b[:end].decode('utf-8').splitlines()))
        if self.header is None and rows: self.header=rows.pop(0)
        return rows

class Live:
    def __init__(self,args):
        self.args=args; self.lock=threading.RLock(); self.proc=None; self.requested_threshold=1.0; self.reset()
    def reset(self):
        self.frames=deque(maxlen=3000); self.raw=deque(maxlen=24000); self.total=self.eligible=self.alerts=self.episodes=self.rejects=0
        self.severity_counts={k:0 for k in ('NORMAL','MODERATE','MODERATE ABNORMAL','NEED ATTENTION')}; self.prev_alert=False; self.last_frame_time=None; self.start=None; self.last_t=None; self.elapsed=0; self.folder=None; self.signal=None; self.log=None; self.tails={}; self.stopping=False; self.rate=None; self.threshold_file=None; self.applied_threshold=None
    def set_threshold(self, value):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0.01<=value<=100:
            raise ValueError('Threshold must be a finite number between 0.01 and 100.')
        with self.lock:
            if self.proc and self.proc.poll() is None:
                if self.stopping: raise RuntimeError('Wait until the recording is saved.')
                self.write_threshold(float(value))
            self.requested_threshold=float(value)
    def write_threshold(self,value):
        temp=self.threshold_file.with_suffix('.tmp')
        temp.write_text(f'{value:.12g}',encoding='utf-8')
        try: os.replace(temp,self.threshold_file)
        finally: temp.unlink(missing_ok=True)
    def start_live(self):
        with self.lock:
            if self.proc and self.proc.poll() is None: raise RuntimeError('A live session is already running.')
            root=self.args.data_dir
            for name in ('adxl345_autoencoder_v5.onnx','adxl345_scaler_v5.joblib','adxl345_rolling_threshold_v5.txt'):
                if not (BASE/'model'/name).is_file(): raise RuntimeError('Missing bundled model/'+name+' in '+str(BASE))
            self.reset(); stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f'); parent=root/'V5_ONNX_Dashboard_Live'; parent.mkdir(parents=True,exist_ok=True)
            self.folder=parent/stamp; self.signal=parent/(stamp+'.stop'); self.log=parent/(stamp+'.log')
            self.threshold_file=parent/(stamp+'.threshold'); self.write_threshold(self.requested_threshold)
            self.tails={k:Tail(self.folder/name) for k,name in [('raw','raw_live.csv'),('scores','window_scores.csv'),('rejects','serial_rejects.csv')]}
            cmd=[sys.executable,'-u',str(BASE/'detector.py'),'--data-dir',str(root),'--port',self.args.port,'--baud',str(self.args.baud),'--seconds',str(self.args.seconds),'--threshold',str(self.requested_threshold),'--threshold-file',str(self.threshold_file),'--output-dir',str(self.folder),'--stop-file',str(self.signal)]
            with self.log.open('w',encoding='utf-8') as log:
                self.proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=str(BASE))
            self.start=time.monotonic()
    def stop_live(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.stopping=True; self.signal.touch()
    def recording_info(self):
        # Called under the session lock. Export only after the writer exits.
        if not self.folder: return None
        finished=self.proc is not None and self.proc.poll() is not None
        files=[n for n in RECORDING_FILES if finished and (self.folder/n).is_file()]
        return dict(id=self.folder.name,folder=str(self.folder),finished=finished,
                    files=files,exit_code=self.proc.poll() if self.proc else None)
    def export_source(self,session,name):
        with self.lock:
            info=self.recording_info()
            if not info or info['id']!=session or not info['finished']:
                raise ValueError('Stop and save the current recording before downloading.')
            if name not in (*RECORDING_FILES,'all.zip'):
                raise ValueError('Unknown recording file.')
            if name!='all.zip' and name not in info['files']:
                raise ValueError('File unavailable for this session.')
            if name=='all.zip' and not info['files']:
                raise ValueError('No recording files were created.')
            return self.folder,self.log,info['files']
    def refresh(self,after):
        with self.lock:
            if self.proc:
                score_rows=self.tails['scores'].read()
                for row in self.tails['raw'].read():
                    if len(row)!=4: continue
                    try: t=int(row[0]); xyz=tuple(map(float,row[1:]))
                    except ValueError: continue
                    if self.last_t is not None:
                        delta=(t-self.last_t)%(2**32)
                        if 0<delta<=10000: self.elapsed+=delta/1e6
                        elif delta>10000: self.elapsed+=delta/1e6 if t>self.last_t else 0
                    self.last_t=t; self.total+=1; self.raw.append((t,xyz,self.elapsed))
                self.rejects+=len(self.tails['rejects'].read())
                buf=list(self.raw); by_t={r[0]:i for i,r in enumerate(buf)}
                if len(buf)>10:
                    dt=buf[-1][2]-buf[0][2]; self.rate=round((len(buf)-1)/dt,2) if dt>0 else None
                for row in score_rows:
                    if len(row)!=10: continue
                    try: w,t,mse,med,status=int(row[0]),int(row[1]),float(row[2]),float(row[3]) if row[3] else None,row[4]; threshold=float(row[5]); severity=row[6]
                    except ValueError: continue
                    idx=by_t.get(t); f=[]; wave=[]; rms=None; latest=[]; elapsed=self.elapsed
                    if idx is not None and idx>=199:
                        window=buf[idx-199:idx+1]; xyz=[r[1] for r in window]; elapsed=window[-1][2]; latest=list(xyz[-1]); cols=list(zip(*xyz)); means=[sum(c)/200 for c in cols]; f=[v for c,m in zip(cols,means) for v in (m,max(c),min(c))]; rms=math.sqrt(sum((v-m)**2 for c,m in zip(cols,means) for v in c)/600); wave=[list(xyz[round(i*199/39)]) for i in range(40)]
                    self.applied_threshold=threshold; self.frames.append((w,[elapsed,mse,med,status,f,rms,wave,latest,threshold,severity])); self.last_frame_time=time.monotonic()
                    if severity in self.severity_counts: self.severity_counts[severity]+=1
                    alert=status=='DEVIATION'; self.eligible+=int(med is not None); self.alerts+=int(alert); self.episodes+=int(alert and not self.prev_alert); self.prev_alert=alert
                code=self.proc.poll(); now=time.monotonic()
                state='stopped' if code==0 else 'error' if code is not None else 'stopping' if self.stopping else 'connecting' if self.last_frame_time is None else 'stale' if now-self.last_frame_time>5 else 'running'
                if state=='connecting' and now-self.start>40: state='stale'
            else: state='idle'
            log=''
            if self.log and self.log.exists():
                with self.log.open('rb') as f:
                    f.seek(max(0,self.log.stat().st_size-4000)); log=f.read().decode('utf-8',errors='replace')[-1800:]
            return dict(state=state,requested_threshold=self.requested_threshold,applied_threshold=self.applied_threshold,port=self.args.port,frames=[[w,f] for w,f in self.frames if w>after],samples=self.total,eligible=self.eligible,severity_counts=self.severity_counts,alerts=self.alerts,episodes=self.episodes,rejects=self.rejects,rate=self.rate,folder=str(self.folder or ''),log=log,recording=self.recording_info())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(r'.')); p.add_argument('--port',default='COM10'); p.add_argument('--baud',type=int,default=921600); p.add_argument('--http-port',type=int,default=5050); p.add_argument('--seconds',type=int,default=600); args=p.parse_args(); args.data_dir=args.data_dir.resolve(); live=Live(args)
    class Handler(BaseHTTPRequestHandler):
        def json(self,data,code=200):
            b=json.dumps(data,allow_nan=False).encode(); self.send_response(code); self.send_header('Content-Type','application/json'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            u=urlparse(self.path)
            if u.path=='/':
                b=(BASE/'dashboard.html').read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
            elif u.path=='/api/state':
                try: self.json(live.refresh(int(parse_qs(u.query).get('after',['0'])[0])))
                except Exception as e: self.json({'error':str(e)},500)
            elif u.path=='/api/download':
                q=parse_qs(u.query); session=q.get('session',[''])[0]; name=q.get('file',[''])[0]
                try: folder,log,files=live.export_source(session,name)
                except ValueError as e: self.json({'error':str(e)},400); return
                # Files are closed and immutable after the detector exits. No arbitrary paths.
                def send_file(f,length,filename,content_type):
                    self.send_response(200); self.send_header('Content-Type',content_type)
                    self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
                    self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(length)); self.end_headers()
                    shutil.copyfileobj(f,self.wfile)
                if name=='all.zip':
                    with tempfile.TemporaryFile() as f:
                        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
                            for n in files: z.write(folder/n,arcname=n)
                            if log and log.is_file(): z.write(log,arcname='detector.log')
                        length=f.tell(); f.seek(0); send_file(f,length,'V5_1_recording_'+session+'.zip','application/zip')
                else:
                    with (folder/name).open('rb') as f:
                        send_file(f,(folder/name).stat().st_size,name,'text/csv' if name.endswith('.csv') else 'application/json')
            else: self.send_error(404)
        def do_POST(self):
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{args.http_port}',f'http://localhost:{args.http_port}'): self.send_error(403); return
            try:
                if self.path=='/api/start': live.start_live()
                elif self.path=='/api/stop': live.stop_live()
                elif self.path=='/api/threshold':
                    length=int(self.headers.get('Content-Length','0'))
                    if not 0<length<=1024: raise ValueError('Invalid request length.')
                    body=json.loads(self.rfile.read(length))
                    live.set_threshold(body['threshold'])
                else: self.send_error(404); return
                self.json({'ok':True})
            except Exception as e: self.json({'error':str(e)},400)
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',args.http_port),Handler)
    print(f'QB60 V5.1 ONNX dashboard: http://127.0.0.1:{args.http_port}\nReplay works without ESP32; live needs bundled model and the existing firmware. Ctrl+C stops the server.',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        live.stop_live(); server.server_close()
        if live.proc and live.proc.poll() is None:
            try: live.proc.wait(timeout=15)
            except subprocess.TimeoutExpired: live.proc.terminate(); print('Forced detector shutdown; review logs.',flush=True)
if __name__=='__main__': main()
