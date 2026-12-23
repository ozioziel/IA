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
crc=collections.defaultdict(list)
for i in mp3: crc[(i.CRC,i.file_size)].append(int(i.filename.rsplit('/',1)[-1][:-4]))
print('MP3 identicos byte a byte', [v for v in crc.values() if len(v)>1])
tam={int(i.filename.rsplit('/',1)[-1][:-4]):i.file_size for i in mp3}
r=pd.read_csv(sys.argv[1]); c=r[r.song_id<=2000]
print('clips', len(c), 'con features >46s:', (c.tmax>46).sum(), 'rango ids', c[c.tmax>46].song_id.min(), c[c.tmax>46].song_id.max(), 'ids con 88 filas', c[c.n==88].song_id.min())
print(c.tmax.describe())
t=pd.Series(tam); print('tam MP3 clips', t[t.index<=2000].describe().round().to_dict())
import io, soundfile as sf
f2=[]
for s in [175,536,296,706,390,758,631,893]:
    m=z.getinfo(f'MEMD_audio/{s}.mp3'); y,sr=sf.read(io.BytesIO(z.read(m)),dtype='float32'); y=y.mean(1) if y.ndim>1 else y; f2.append((s,y,sr))
import numpy as np, scipy.signal as ss
for (a1,y1,q),(b1,y2,_) in zip(f2[::2],f2[1::2]):
    k=ss.correlate(y1[::8],y2[::8],mode='full',method='fft'); p=abs(k).max()/(np.linalg.norm(y1[::8])*np.linalg.norm(y2[::8])); print(a1,b1,len(y1)/q,len(y2)/q,'corr max',round(float(p),3),'desfase s',round((int(abs(k).argmax())-len(y2[::8])+1)*8/q,2), 'tmax', r[r.song_id.isin([a1,b1])].tmax.tolist())
