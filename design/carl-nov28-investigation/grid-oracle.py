"""Independent executable check of proposed centered-grid pair algebra; no production implementation."""
from fractions import Fraction
from pathlib import Path
import json, random

def bucket(delta,fs):
    sign=1 if delta>=0 else -1
    width=Fraction(fs,4000)
    return sign*((2*abs(delta)*width.denominator+width.numerator)//(2*width.numerator))

def auto(rows,fs):
    out=[0]*401
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            d=abs(b-a)
            if Fraction(d,fs)>Fraction(1,20):continue
            j=bucket(d,fs)
            out[200+j]+=1
            if j:out[200-j]+=1
    return out

def cross(left,right,fs):
    out=[0]*401
    for a in left:
        for b in right:
            if Fraction(abs(b-a),fs)>Fraction(1,20):continue
            out[200+bucket(b-a,fs)]+=1
    return out
rng=random.Random(1428);n=0
for fs in [20000,25000,30000,32000,44100]:
    for _ in range(40):
        a=sorted(rng.randrange(0,5000) for i in range(rng.randrange(1,35)))
        b=sorted(rng.randrange(0,5000) for i in range(rng.randrange(1,35)))
        aa,bb,ab,ba,merged=auto(a,fs),auto(b,fs),cross(a,b,fs),cross(b,a,fs),auto(sorted(a+b),fs)
        assert ab==ba[::-1]
        expected=[0]*401;expected[200]=aa[200]+bb[200]+ab[200]
        for k in range(1,201):
            expected[200+k]=expected[200-k]=aa[200+k]+bb[200+k]+ab[200+k]+ab[200-k]
        assert merged==expected
        # Independent rational-center distance check, with outer clipping.
        for d in [0,1,3,4,7,8,11,12,fs//20,fs//20+1]:
            if Fraction(d,fs)>Fraction(1,20):continue
            distances=[abs(Fraction(d,fs)-Fraction(k,4000)) for k in range(201)]
            smallest=min(distances)
            nearest=max(k for k,v in enumerate(distances) if v==smallest)
            assert bucket(d,fs)==nearest
        n+=1
assert bucket(4,32000)==1 and bucket(-4,32000)==-1
assert bucket(1500,30000)==200 and bucket(-1500,30000)==-200
report={'scope':'Pure independent oracle for selected proposed centered-grid algebra; does not test a production kernel, threading, store, or GUI.','cases':n,'sample_rates':[20000,25000,30000,32000,44100],'checks':['raw merge central/noncentral algebra equals direct all-pairs','canonical cross reversal','rational nearest-center edges and outward ties','inclusive +-50ms endpoints'],'result':'passed'}
p=Path('/tmp/phy-carl-investigation-grid-oracle.json');p.write_text(json.dumps(report,indent=2)+'\n');print(p.read_text())
