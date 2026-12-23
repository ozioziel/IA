import io, sys, zipfile, urllib.request, collections, struct
import pandas as pd
U='https://cvml.unige.ch/databases/DEAM/DEAM_audio.zip'; N=1343203527
def rango(a,b):
    r=urllib.request.Request(U,headers={'Range':f'bytes={a}-{b}'}); x=urllib.request.urlopen(r,timeout=60)
    assert x.status==206; return x.read()
class R(io.RawIOBase):
    p=0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:N+o}[w]; return s.p
    def readinto(s,b):
        if s.p>=N: return 0
        d=rango(s.p,min(N,s.p+len(b))-1); b[:len(d)]=d; s.p+=len(d); return len(d)
z=zipfile.ZipFile(io.BufferedReader(R(),1<<20))
n=[i for i in z.infolist() if not i.is_dir()]
print(len(n), collections.Counter((i.filename.rsplit('/',1)[0], i.filename.rsplit('.',1)[-1]) for i in n))
mp3=[i for i in n if i.filename.lower().endswith('.mp3')]
st=[i.filename.rsplit('/',1)[-1][:-4] for i in mp3]
print([i.filename for i in mp3[:4]], 'no numericos', [s for s in st if not s.isdigit()][:8], 'repetidos', len(st)-len(set(st)))
a=set(pd.read_csv('datos/annotations/annotations averaged per song/dynamic (per second annotations)/arousal.csv').song_id)
ids={int(s) for s in st if s.isdigit()}
print('anotadas sin audio', sorted(a-ids), 'audio sin anotar', len(ids-a))
print('descomprimido GB', sum(i.file_size for i in n)/1e9)
import soundfile as sf
for s in (2,10,1000,2001):
    m=[i for i in mp3 if i.filename.endswith(f'/{s}.mp3')]
    if m:
        try: q=sf.info(io.BytesIO(z.read(m[0]))); print(s,q.duration,q.samplerate,q.channels)
        except Exception as e: print(s,e)
