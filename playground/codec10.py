"""P10K voices: 4-byte magic, then one big integer holding every weight (rANS, one step byte and one prior byte per tensor)."""
import math
import numpy as np
from base import nano_tiny as nt
IDS=[1,2,3,4,8,10,11,12,13,15,17,18,19,20,21,22,23,24,25,26,28,30,31,32,33,34,35,36,38,39,41,44,50,51,54,59,60,61,62,66,74,88,92,96,100,102,108,109,120,121,122,126,128,161,0,162,0,163,0,164,0,165,0]
def decode10(raw):
    assert raw[:4]==b'P10K'
    x=int.from_bytes(raw[4:],'big')
    def W(*s):
        nonlocal x
        c,p=x%256,x//256%256+1
        x>>=16
        f=[int(9e5*math.exp(-abs(i-127)**1.4*8/p))+9 for i in range(255)]
        T,q=sum(f),[]
        for _ in range(math.prod(s)):
            x,a=divmod(x,T)
            i=0
            while a>=f[i]:
                a-=f[i];i+=1
            x=x*f[i]+a
            q.append(i-127)
        return np.array(q,float).reshape(s)*2**(c/12-13)
    def block():
        dw,dwb,nw,p1,p1b,p2,p2b,g=W(5,40).T,W(40),W(40),W(40,40).T,W(40),W(40,40).T,W(40),W(40)
        return nt._Block(dw,dwb,nw,np.zeros(40),p1,p1b,p2,p2b,g)
    e=W(len(IDS),8)
    emb=np.zeros((166,8))
    for i,r in zip(IDS,e):
        if i:emb[i]=r
    pw,pb=W(8,40).T,W(40)
    tok=[block() for _ in range(2)]
    dw,db,sw,sb=W(40),float(W(1)[0]),W(3,40).T,W(40)
    frm=[block() for _ in range(3)]
    out=np.array([.05,.3]+[1.]*64)
    hw,hb=W(40,66).T*out[:,None],W(66)*out
    return nt.TinyWeights(166,8,40,5,1,emb,pw,pb,tok,dw,db,sw,sb,frm,hw,hb,nt.SynthParams(np.zeros(80),True,True,40,24,512))
