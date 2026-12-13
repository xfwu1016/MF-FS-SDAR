"""Appendix G. Matched tolerance, exact product-error bound and a separate PPA accuracy audit.
Run from any directory with Python 3.10+ and NumPy. No training, test or validation labels enter.
"""
import argparse, csv, hashlib, math
from pathlib import Path
from fractions import Fraction as F
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/estimator_budget38/fits.npz'
LAM = float.fromhex(float(2*math.sqrt(math.log(40)/100)).hex())
TOL, CAP, CHECK = 1e-8, 200000, 20


def dyadic(a):
    """Convert finite real binary64 entries to integers over a common power of two."""
    items = [float(t).as_integer_ratio() for t in a.flat]
    d = max(q for _, q in items)
    return np.array([p*(d//q) for p, q in items], dtype=object).reshape(a.shape), d


def l1(x):
    z,d = dyadic(x)
    return F(int(abs(z).sum()), d)


def upper_sqrt(q):
    """Rational upper bound, certified by integer square comparison."""
    scale = 1 << 150
    v = math.isqrt((q.numerator*scale**2)//q.denominator)
    return F(v+1, scale) if q else F(0)


def curvature(a):
    # Q need not be exactly orthogonal. H>0 proves that Q has full rank.
    q, den = dyadic(np.linalg.eigh(a)[1])
    v, dv = dyadic(a)
    t = (q.T@v)@q
    h = min(2*t[i,i]-sum(abs(t[i])) for i in range(len(a)))
    g = max(abs(q.T@q).sum(axis=1))
    assert h>0 and g>0
    return F(int(h), int(dv*g))


def exact_residual(A,C,b,x):
    a,da=dyadic(A)
    c,dc=dyadic(C)
    d,dd=dyadic(x)
    k,db=dyadic(b)
    den=2*da*dc*dd
    m=max(den,db)
    return (((a@d)@c+(c@d)@a)*(m//den)-k*(m//db)), m


def radius(A,C,b,x):
    r,m=exact_residual(A,C,b,x)
    return F(int(abs(r).max()),m)


def dt_interval(A,C,b,t):
    """D-trace mass enclosure at the common lambda, using the stored raw APG reference."""
    ell=F(LAM)
    r,m=exact_residual(A,C,b,t)
    den=max(m,ell.denominator)
    u=ell.numerator*(den//ell.denominator)
    total=0
    for x,y in zip(t.flat, r.flat):
        v=int(y)*(den//m)
        g=v+u if x>0 else v-u if x<0 else max(0,abs(v)-u)
        total+=g*g
    a=curvature(A)*curvature(C)
    err=len(A)*upper_sqrt(F(total,den*den))/a
    return l1(t)-err,l1(t)+err,a


def solve(A,C,b):
    """Prescribed PPA, tighter checking targets. W and the D-trace reference are unavailable here."""
    op=lambda x:.5*((A@x)@C+(C@x)@A)
    L=np.linalg.norm(A,2)*np.linalg.norm(C,2)
    mu,eta=1/L,1.01*L
    x=np.zeros_like(b); z=x.copy(); u=x.copy(); previous=-b.copy()
    for k in range(1,CAP+1):
        v=x+op(u)/eta
        x=np.sign(v)*np.maximum(np.abs(v)-1/eta,0)
        z=np.clip(z-u/mu,-LAM,LAM)
        ax=op(x)
        r=ax-z-b
        u=u-mu/2*(2*r-previous)
        previous=r
        if k%CHECK==0:
            eps=max(0.,float(np.max(np.abs(ax-b)))-LAM)
            vf=-u/max(1.,float(np.max(np.abs(op(u)))))
            pobj=float(np.sum(abs(x)))
            dobj=-float(np.sum(vf*b))-LAM*float(np.sum(abs(vf)))
            gap=abs(pobj-dobj)/max(1.,pobj,abs(dobj))
            if eps<=TOL and gap<=TOL:
                break
    return (x+x.T)*.5,k,gap,eps


def repair(A,C,b,W,x):
    ell=F(LAM)
    rx=radius(A,C,b,x)
    rw=radius(A,C,b,W)
    assert rw<ell
    theta=0.
    if rx>ell:
        q=(rx-ell+ell/F(10**10))/(rx-rw)
        theta=float(q)
        if F(theta)<q: theta=math.nextafter(theta,math.inf)
    assert 0<=theta<=1
    y=(1-theta)*x+theta*W
    y=(y+y.T)*.5
    ry=radius(A,C,b,y)
    assert np.array_equal(y,y.T) and ry<=ell
    return y,theta,rx,ry,rw


def analytic():
    # Check Eq. D.2 with rational arithmetic, including the linear-program lower bound.
    A=np.array([[2,3],[3,5]],dtype=object)
    C=np.array([[4,4],[4,5]],dtype=object)
    E=np.array([[1,0],[0,0]],dtype=object)
    op=lambda x:((A@x)@C+(C@x)@A)*F(1,2)
    ds=-E[::-1,::-1]*F(1,24)
    dt=-E*F(1,16)
    rd,rt=[op(d)-(A-C) for d in (ds,dt)]
    assert rd[0,0]==F(3,2)==abs(rd).max() and rd[1,1]==-F(25,24)
    assert rt[0,0]==F(3,2) and max(abs(rt[0,1]),abs(rt[1,1]))<F(3,2)
    assert op(E)[1,1]==12 and np.count_nonzero(abs(op(E))>=12)==1
    assert abs(ds).sum()/2==F(1,48) and abs(dt).sum()/2==F(1,32)
    # Finite checks of the bounded-input construction, with delta normalised to 1.
    for h in (F(1,32), F(1,1024), F(1,2**20)):
        for s in (-1,1):
            a,b=F(1,2)-2*h,F(1,2)+s*h
            assert 0<a<F(1,2) and a+b<1 and a*b<F(1,4)
            assert (s==1 and F(1,2)<b<1) or (s==-1 and 0<b<F(1,2))
            assert min(a, min(b,1-b))>=F(1,2)-2*h


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    analytic()
    rows=[]; exact=[]; fits={}
    with np.load(SOURCE,allow_pickle=False) as data:
        for i in range(5):
            A,C,b,W,t,x0=[data[f'rep{i}_{k}'] for k in ('A','C','b','W','DT_raw','PPA')]
            assert all(np.array_equal(a,a.T) for a in (A,C,b,W,t))
            x,k,gap,eps=solve(A,C,b)
            y,theta,rx,ry,rw=repair(A,C,b,W,x)
            lo,hi,curv=dt_interval(A,C,b,t)
            mass=l1(y)
            assert lo>0
            gain=100*(1-mass/lo)
            raw=radius(A,C,b,x0)-F(LAM)
            rows.append(dict(replicate=i,steps=k,targets_met=gap<=TOL and eps<=TOL,
                            archived_excess=float(raw),tighter_excess=float(max(0,rx-F(LAM))),
                            relative_objective_difference=gap,theta=theta,feasibility_margin=float(F(LAM)-ry),
                            feasible_mass=float(mass),dt_lower=float(lo),dt_upper=float(hi),
                            guaranteed_reduction_pct=float(gain),strict_separation=mass<lo))
            exact.append(dict(replicate=i,lambda_D=F(LAM),archived_excess=raw,
                              curvature=curv,W_residual=rw,tighter_residual=rx,mixing_weight=F(theta),
                              returned_residual=ry,feasible_mass=mass,dt_lower=lo,dt_upper=hi,
                              guaranteed_reduction_pct=gain))
            fits[f'rep{i}_tighter']=x
            fits[f'rep{i}_feasible']=y
            print(i, k, 'verified margin',float(F(LAM)-ry),'mass',float(mass),'strict separation',mass<lo,flush=True)
    for name,records in [('path.csv',rows),('exact.csv',exact)]:
        with (out/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            w.writeheader();w.writerows(records)
    np.savez_compressed(out/'witnesses.npz',**fits)
    (out/'source.sha256').write_text(hashlib.sha256(SOURCE.read_bytes()).hexdigest()+'  results/estimator_budget38/fits.npz\n',encoding='utf-8')


if __name__=='__main__':
    main()
