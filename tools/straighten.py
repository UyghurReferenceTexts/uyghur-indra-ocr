"""Straighten curved text lines near the edges of a scanned page.
In horizontal bands, find the tilt and the bend at the left and right edge that make the text rows sharpest,
then shift the page columns up or down. Letters are not stretched. 
usage: python straighten.py <folder with page PNGs> <new folder> [processes]
The original images are never changed. The new files keep their names. Run it again after a stop: finished pages are skipped.
Needs: pip install numpy opencv-python"""
import sys, os, glob, numpy as np, cv2
def shifts(xs, p):
    s, r, l = p                                   # tilt over the width, bend at right edge, bend at left edge (pixels)
    return s*(xs-0.5) + r*np.clip((xs-0.55)/0.45,0,None)**2 + l*np.clip((0.45-xs)/0.45,0,None)**2
def sharp(cols, xs, p, pad):
    d=np.rint(shifts(xs,p)).astype(int); h=cols.shape[1]-2*pad; acc=np.zeros(h)
    for c,k in zip(cols,d): acc+=c[pad+k:pad+k+h]
    return float(np.square(np.diff(acc)).sum())
def straighten(g, bands=9, step=24):
    H,W=g.shape; ink=(g<128).astype(np.float32); cx=np.where(ink.mean(0)>0.01)[0]; x0,x1=cx.min(),cx.max()
    n=(x1-x0)//step; cols=np.stack([ink[:,x0+i*step:x0+(i+1)*step].sum(1) for i in range(n)]); xs=(np.arange(n)+.5)/n
    ys=np.linspace(0,H,bands+2)[1:-1]; half=int(H/(bands+1)); pad=70; P=[]
    big=np.pad(cols,((0,0),(half+pad,half+pad)))
    for y in ys:
        c=big[:,int(y):int(y)+2*(half+pad)]; best=(sharp(c,xs,(0,0,0),pad),(0,0,0))
        for st in (12,6,3,1.5):
            imp=True
            while imp:
                imp=False; b=best[1]
                for k in range(3):
                    for sg in(-st,st):
                        q=list(b); q[k]+=sg
                        if max(abs(v) for v in q)>60: continue
                        v=sharp(c,xs,q,pad)
                        if v>best[0]*1.002: best=(v,tuple(q)); imp=True
        P.append(best[1])
    P=np.array(P,float); Q=P.copy()
    for i in range(1,len(P)-1): Q[i]=np.median(P[i-1:i+2],0)   # one odd band does not decide alone
    yy=np.arange(H); xx=(np.arange(W)-x0)/(x1-x0); xx=np.clip(xx,-.05,1.05)
    p=np.stack([np.interp(yy,ys,Q[:,k]) for k in range(3)],1)
    d=p[:,:1]*(xx-0.5)+p[:,1:2]*np.clip((xx-0.55)/0.45,0,None)**2+p[:,2:3]*np.clip((0.45-xx)/0.45,0,None)**2
    mx=np.broadcast_to(np.arange(W,dtype=np.float32),(H,W)); my=(yy[:,None]+d).astype(np.float32)
    return cv2.remap(g,mx.copy(),my,cv2.INTER_LINEAR,borderValue=255),Q
def job(a):
    f,o=a; name=os.path.basename(f); out=os.path.join(o,name); cv2.setNumThreads(1)
    g=cv2.imdecode(np.fromfile(f,np.uint8),0)          # fromfile/tofile: also works with Uyghur folder names on Windows
    if g is None: return name,'CANNOT READ'
    try: r,Q=straighten(g); note='bend up to %d px'%np.abs(Q).max()
    except Exception as e: r,note=g,'kept as it is (%s)'%e
    tmp=out+'.tmp'; cv2.imencode('.png',r)[1].tofile(tmp); os.replace(tmp,out)
    return name,note
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    src,dst=sys.argv[1:3]; n=int(sys.argv[3]) if len(sys.argv)>3 else max(1,(os.cpu_count() or 2)//2)
    if os.path.abspath(src)==os.path.abspath(dst): sys.exit('The new folder must be a different folder.')
    os.makedirs(dst,exist_ok=True); F=sorted(glob.glob(os.path.join(glob.escape(src),'*.png')))
    todo=[(f,dst) for f in F if not os.path.exists(os.path.join(dst,os.path.basename(f)))]
    print('%d pages, %d to do'%(len(F),len(todo)))
    with ProcessPoolExecutor(n) as ex:
        for k,r in enumerate(ex.map(job,todo),1): print('%d/%d'%(k,len(todo)),*r,flush=True)
