"""Matched-tolerance estimator audit on all five existing p=40 network datasets.

LP points are separate estimator references and never PPA endpoints. All source
data, tuning, predictions and historical results remain untouched. Candidate
points and duals are certified against the exact stored binary64 covariance
arrays and independently rounded target by integer/dyadic arithmetic.
"""
from pathlib import Path
import argparse,hashlib,json,math,sys
from fractions import Fraction as F
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def exact_l1(x):return sum((F(float(v)).__abs__() for v in x.flat),F(0))

def fraction_sqrt_upper(value,dy):
    """A dyadic upper bound on a nonnegative rational square root."""
    assert value>=0
    answer=math.sqrt(dy.upward(value))
    while F(answer)**2<value:answer=math.nextafter(answer,math.inf)
    return F(answer)

def certified_curvature(A,Q,dy):
    """Congruence/Gershgorin certificate for the exact binary64 matrix.

    ||Q^TQ-I||F<1 proves Q invertible. If B=Q^TAQ has positive
    Gershgorin lower bound h, A is positive definite and
    lambda_min(A)>=h/||Q||2^2>=h/(1+||Q^TQ-I||F).
    """
    assert np.array_equal(A,A.T) and Q.shape==A.shape
    ai,da=dy.as_integer_array(A);qi,dq=dy.as_integer_array(Q)
    gram=qi.T@qi;dg=dq*dq
    gram_error=gram-np.eye(len(A),dtype=object)*dg
    error2=F(sum(int(v)**2 for v in gram_error.flat),dg*dg)
    error_upper=fraction_sqrt_upper(error2,dy);assert error_upper<1
    transformed=(qi.T@ai)@qi;den=da*dq*dq
    gersh=min(F(int(transformed[i,i])-sum(abs(int(transformed[i,j])) for j in range(len(A)) if j!=i),den) for i in range(len(A)))
    assert gersh>0
    lower=gersh/(1+error_upper)
    return lower,dict(gram_error_frobenius_upper_exact=str(error_upper),
        congruence_gershgorin_lower_exact=str(gersh),eigenvalue_lower_exact=str(lower))

def dtrace_accuracy_certificate(A,C,b,D,lam,Q_A,Q_C,dy):
    """Bound the exact D-trace optimizer's l1 mass from a saved finite point.

    For a strongly convex objective with curvature a and g in its
    subdifferential, ||D-D*||F<=||g||F/a. The matrix l1 difference is
    at most p||D-D*||F. All quantities are bounded on the exact saved
    binary64 inputs; this is not a statement about PPA convergence.
    """
    ac,certA=certified_curvature(A,Q_A,dy);cc,certC=certified_curvature(C,Q_C,dy)
    ai,da=dy.as_integer_array(A);ci,dc=dy.as_integer_array(C)
    di,dd=dy.as_integer_array(D);bi,db=dy.as_integer_array(b)
    image=(ai@di)@ci+(ci@di)@ai;denimage=2*da*dc*dd
    den=max(denimage,db,lam.denominator)
    residual=image*(den//denimage)-bi*(den//db)
    threshold=lam.numerator*(den//lam.denominator)
    subgradient=[]
    for entry,r in zip(D.flat,residual.flat):
        r=int(r)
        if entry>0:g=r+threshold
        elif entry<0:g=r-threshold
        elif r>threshold:g=r-threshold
        elif r< -threshold:g=r+threshold
        else:g=0
        subgradient.append(g)
    norm2=F(sum(v*v for v in subgradient),den*den)
    norm_upper=fraction_sqrt_upper(norm2,dy)
    curvature=ac*cc;distance=norm_upper/curvature;mass_error=len(A)*distance
    mass=exact_l1(D);interval=[max(F(0),mass-mass_error),mass+mass_error]
    return dict(A_curvature_certificate=certA,C_curvature_certificate=certC,
        dtrace_strong_curvature_lower_exact=str(curvature),
        dtrace_subgradient_norm_upper_exact=str(norm_upper),
        dtrace_parameter_distance_upper_exact=str(distance),
        dtrace_entrywise_mass_uncertainty_upper_exact=str(mass_error),
        exact_dtrace_optimizer_mass_interval_exact=list(map(str,interval)),
        interpretation='Strong-convexity enclosure of the exact matched-lambda D-trace optimizer mass using the strict-APG raw point; distinct from the actual feasible comparison point and from all PPA evidence.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/estimator_budget38')
    args=parser.parse_args();root=args.source.resolve();out=args.output.resolve()
    out.mkdir(exist_ok=True)
    sys.path.insert(0,str(root/'code'))
    import run_revision22 as ex
    import audit_feasibility35 as dy
    raw=pd.read_csv(root/'results/differential_network_raw.csv')
    selected=raw[raw.p.eq(40)]
    assert len(selected)==10 and selected.c.eq(2).all() and selected.converged.all()
    rows=[];certificates=[];arrays={}
    def normL(A,C,x):return dy.exact_residual(A,np.zeros_like(A),C,x)
    def feasible(A,b,C,x,lam,W,rhow):
        rho=dy.exact_residual(A,b,C,x)
        if rho<=lam:return x,rho,F(0)
        # Leave a small positive residual margin, then verify the rounded point.
        theta=min(1.,dy.upward((rho-lam+lam/F(10**10))/(rho-rhow)))
        for _ in range(40):
            y=(1-theta)*x+theta*W;y=(y+y.T)*.5
            rhoy=dy.exact_residual(A,b,C,y)
            if rhoy<lam:return y,rhoy,F(theta)
            theta=min(1.,theta*2)
        raise ValueError('Feasible convex correction failed')
    with threadpool_limits(limits=1):
      for rep in range(5):
        p=40;seed=ex.SEED+rep;model=ex.make_cov_only_model(p,seed)
        X1,X2=ex.sample_data(100,100,model,seed+100)
        V1,V2=ex.sample_data(100,100,model,seed+200)
        A,C=[np.cov(x,rowvar=False,bias=True) for x in (X1,X2)]
        AV,CV=[np.cov(x,rowvar=False,bias=True) for x in (V1,V2)]
        b=A-C;truth=model[4];lam=float(2*math.sqrt(math.log(p)/100));lamq=F(lam)
        upper=np.triu_indices(p);edges=np.triu_indices(p,1)
        m=len(upper[0]);weights=np.where(upper[0]==upper[1],1.,2.)
        W=np.linalg.inv(C)-np.linalg.inv(A);W=(W+W.T)*.5
        rhoW=dy.exact_residual(A,b,C,W);assert rhoW<lamq
        columns=[]
        for i,j in zip(*upper):
            E=np.zeros((p,p));E[i,j]=E[j,i]=1
            columns.append(ex.op_L(E,A,C)[upper])
        M=np.array(columns).T
        double=np.block([[M,-M],[-M,M]])
        costs=np.tile(weights,2)
        rhs=np.r_[b[upper]+lam,-b[upper]+lam]
        opt=linprog(costs,A_ub=double,b_ub=rhs,bounds=(0,None),method='highs',
            options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9,'ipm_optimality_tolerance':1e-10})
        assert opt.success,opt.message
        y=opt.x[:m]-opt.x[m:];Dlp=np.zeros((p,p));Dlp[upper]=y;Dlp[(upper[1],upper[0])]=y
        Dlp,rlp,mixlp=feasible(A,b,C,Dlp,lamq,W,rhoW)
        alpha,beta=opt.ineqlin.marginals[:m],opt.ineqlin.marginals[m:]
        uv=beta-alpha;dual=np.zeros((p,p));dual[upper]=uv/weights;dual[(upper[1],upper[0])]=uv/weights
        dualnorm=normL(A,C,dual)
        if dualnorm>1:dual=dual/dy.upward(dualnorm*(1+F(1,10**12)))
        assert normL(A,C,dual)<=1
        lower=-sum((F(float(v))*F(float(q)) for v,q in zip(dual.flat,b.flat)),F(0))-lamq*exact_l1(dual)
        upperq=exact_l1(Dlp)
        assert F(0)<=lower<=upperq and (upperq-lower)/max(F(1),upperq)<F(1,10**6)
        # Reconstruct historical PPA endpoint and verify its published identity.
        P,diag=ex.ppa(lambda d:ex.op_L(d,A,C),b,lam,np.linalg.norm(A,2)*np.linalg.norm(C,2))
        source=selected[(selected.replicate==rep)&(selected.method=='MF-FS-SDAR')].iloc[0]
        assert diag['iterations']==int(source.iterations)
        assert np.isclose(np.linalg.norm(P-truth)/np.linalg.norm(truth),source.relative_frobenius,rtol=1e-9,atol=1e-11)
        original_dt,original_dt_diag=ex.dtrace(A,C,lam)
        original_dt_row=selected[(selected.replicate==rep)&(selected.method=='D-trace')].iloc[0]
        assert original_dt_diag['iterations']==int(original_dt_row.iterations)
        assert np.isclose(np.linalg.norm(original_dt-truth)/np.linalg.norm(truth),original_dt_row.relative_frobenius,rtol=1e-9,atol=1e-11)
        # Same D-trace APG map, tighter stopping, no tuning or model selection.
        bound=float(np.linalg.norm(A,2)*np.linalg.norm(C,2));D=np.zeros_like(b);Y=D.copy();t=1
        for it in range(1,200001):
            Dn=ex.soft(Y-(ex.op_L(Y,A,C)-b)/bound,lam/bound)
            tn=(1+math.sqrt(1+4*t*t))/2;Y=Dn+(t-1)/tn*(Dn-D);D,t=Dn,tn
            if it%20==0:
                mapping=bound*(D-ex.soft(D-(ex.op_L(D,A,C)-b)/bound,lam/bound))
                normalized=float(np.linalg.norm(mapping)/max(1.,np.linalg.norm(b),np.linalg.norm(D)))
                if normalized<=1e-11:break
        assert normalized<=1e-11
        D=(D+D.T)*.5
        dt_raw=D.copy();Ddt,rdt,mixdt=feasible(A,b,C,D,lamq,W,rhoW)
        massdt=exact_l1(Ddt);reduction=(massdt-upperq)/massdt
        assert reduction>=-F(1,10**7),'Certified DS upper exceeded Dtrace competitor materially'
        cases=[('Archived PPA replay',P,dy.exact_residual(A,b,C,P),F(0)),
               ('Archived D-trace replay',original_dt,dy.exact_residual(A,b,C,original_dt),F(0)),
               ('Dantzig LP feasible reference',Dlp,rlp,mixlp),
               ('D-trace strict APG raw',dt_raw,dy.exact_residual(A,b,C,dt_raw),F(0)),
               ('D-trace feasible reference',Ddt,rdt,mixdt)]
        for name,fit,rho,mix in cases:
            support=abs(fit[edges])>1e-4;true=abs(truth[edges])>1e-4
            tp=int((support&true).sum());fp=int((support&~true).sum());fn=int((~support&true).sum())
            loss=float(.5*np.sum(fit*ex.op_L(fit,AV,CV))-np.sum(fit*(AV-CV)))
            rows.append(dict(p=p,replicate=rep,method=name,c=2,lambda_value=lam,
                entrywise_mass=float(exact_l1(fit)),residual_upper=dy.upward(rho),
                exactly_feasible=bool(rho<=lamq),positive_excess_upper=dy.upward(max(F(0),rho-lamq)),
                coefficient_mixing_weight=float(mix),selected_edges=int(support.sum()),
                true_positives=tp,false_positives=fp,false_negatives=fn,support_f1=2*tp/(2*tp+fp+fn),
                relative_frobenius=float(np.linalg.norm(fit-truth)/np.linalg.norm(truth)),validation_loss=loss,
                dtrace_tight_iterations=it,dtrace_normalized_mapping=normalized))
        Q_A=np.linalg.eigh(A)[1];Q_C=np.linalg.eigh(C)[1]
        accuracy=dtrace_accuracy_certificate(A,C,b,dt_raw,lamq,Q_A,Q_C,dy)
        lo_dt,hi_dt=map(F,accuracy['exact_dtrace_optimizer_mass_interval_exact'])
        accuracy['relative_mass_gain_vs_exact_DT_optimizer_interval_exact']=[str(1-upperq/lo_dt),str(1-lower/hi_dt)]
        certificates.append(dict(replicate=rep,strict_dtrace_accuracy=accuracy,lp_primal_upper_exact=str(upperq),lp_dual_lower_exact=str(lower),
            lp_relative_interval_width_upper=dy.upward((upperq-lower)/max(F(1),upperq)),
            lp_dual_image_max_exact=str(normL(A,C,dual)),lp_residual_exact=str(rlp),
            dtrace_feasible_mass_exact=str(massdt),dtrace_feasible_residual_exact=str(rdt),
            certified_mass_reduction_lower=dy.downward(reduction),
            relative_mass_gain_interval_exact=[str((massdt-upperq)/massdt),str((massdt-lower)/massdt)],
            mass_gain_interpretation='Entrywise-mass reduction relative to the explicitly feasible D-trace comparison point; not an assertion about the exact D-trace optimum or statistical accuracy.',
            lp_status=opt.message,
            A_sha256=dy.array_hash(A),C_sha256=dy.array_hash(C),b_sha256=dy.array_hash(b),
            truth_sha256=dy.array_hash(truth)))
        for name,array in [('A',A),('C',C),('b',b),('truth',truth),('validation_A',AV),('validation_C',CV),
                           ('LP',Dlp),('LP_dual',dual),('DT_original',original_dt),('DT_raw',dt_raw),('DT_feasible',Ddt),('W',W),('PPA',P),('lambda',np.array(lam)),('Q_A',Q_A),('Q_C',Q_C)]:arrays[f'rep{rep}_{name}']=array
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False,float_format='%.17g')
        print(json.dumps({'replicate':rep,'DS_mass':float(upperq),'DT_mass':float(massdt),
            'mass_reduction_percent':100*float(reduction),'LP_interval_relative_width':float((upperq-lower)/max(F(1),upperq)),
            'LP_error':rows[-3]['relative_frobenius'],'DT_error':rows[-1]['relative_frobenius']}),flush=True)
    np.savez_compressed(out/'fits.npz',**arrays)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False,float_format='%.17g')
    summary=dict(passed=True,scope='All five pre-existing p40 selected network datasets at c=2; independent estimator-reference audit. LP never initialises PPA, changes its endpoint, or supplies classification predictions.',
        schema='estimator-budget-38-v1',source_root='.',
        environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=__import__('scipy').__version__,blas_thread_limit=1),
        LP_solver=dict(implementation='scipy.optimize.linprog',method='highs',primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,ipm_optimality_tolerance=1e-10),
        cohort=dict(p=40,replicates=list(range(5)),selection='Original selected c=2 retained for both estimators in all five pre-existing datasets.',all_five_included=True,new_tuning_or_classification=False),
        evidence_roles=dict(LP='Separate estimator reference only; never a PPA endpoint, initial state, convergence proof or current prediction.',PPA='Reconstruction of the five unchanged original selected endpoints; iteration counts and errors checked.',Dtrace_original='Original selected-fit map/tolerance, reconstructed and checked against archived rows.',Dtrace_strict='Same APG map with normalized gradient-mapping tolerance1e-11; feasible reference is a tiny explicitly recorded correction towards W.'),
        source_script_sha256=sha(root/'code/run_revision22.py'),
        frozen_raw_sha256=sha(root/'results/differential_network_raw.csv'),checker_sha256=sha(Path(__file__)),
        certificates=certificates,files={name:sha(out/name) for name in ('metrics.csv','fits.npz')})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('All five matched-tolerance estimator-reference audits passed.',flush=True)



def verify():
    """Recheck saved arrays, exact primal/dual certificates and printed metrics only."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'results/estimator_budget38')
    args=parser.parse_args();root=args.source.resolve();out=args.output.resolve()
    sys.path.insert(0,str(root/'code'))
    import audit_feasibility35 as dy
    import run_revision22 as ex
    report=json.loads((out/'summary.json').read_text(encoding='utf-8-sig'))
    assert report['schema']=='estimator-budget-38-v1' and report['passed']
    assert report['checker_sha256']==sha(Path(__file__))
    assert report['source_script_sha256']==sha(root/'code/run_revision22.py')
    assert report['frozen_raw_sha256']==sha(root/'results/differential_network_raw.csv')
    assert all(sha(out/name)==checksum for name,checksum in report['files'].items())
    table=pd.read_csv(out/'metrics.csv',float_precision='round_trip');original=pd.read_csv(root/'results/differential_network_raw.csv',float_precision='round_trip')
    assert len(table)==25 and set(table.replicate)==set(range(5))
    names={'Archived PPA replay':'PPA','Archived D-trace replay':'DT_original',
        'Dantzig LP feasible reference':'LP','D-trace strict APG raw':'DT_raw','D-trace feasible reference':'DT_feasible'}
    with threadpool_limits(limits=1),np.load(out/'fits.npz',allow_pickle=False) as z:
      assert set(z.files)=={f'rep{rep}_{key}' for rep in range(5) for key in ['A','C','b','truth','validation_A','validation_C','LP','LP_dual','DT_original','DT_raw','DT_feasible','W','PPA','lambda','Q_A','Q_C']}
      for rep,cert in enumerate(report['certificates']):
        get=lambda key:z[f'rep{rep}_{key}']
        A,C,b,truth=(get(key) for key in ['A','C','b','truth']);lam=F(float(get('lambda')))
        assert cert['replicate']==rep and float(lam)==float(2*math.sqrt(math.log(40)/100))
        for key,array in [('A',A),('C',C),('b',b),('truth',truth)]:assert dy.array_hash(array)==cert[key+'_sha256']
        seed=ex.SEED+rep;model=ex.make_cov_only_model(40,seed)
        X1,X2=ex.sample_data(100,100,model,seed+100)
        regenerated=[np.cov(x,rowvar=False,bias=True) for x in (X1,X2)]
        assert np.array_equal(A,regenerated[0]) and np.array_equal(C,regenerated[1]) and np.array_equal(b,A-C) and np.array_equal(truth,model[4])
        upper=exact_l1(get('LP'));v=get('LP_dual')
        norm=dy.exact_residual(A,np.zeros_like(A),C,v)
        lower=-sum((F(float(a))*F(float(c)) for a,c in zip(v.flat,b.flat)),F(0))-lam*exact_l1(v)
        assert norm<=1 and norm==F(cert['lp_dual_image_max_exact'])
        assert lower==F(cert['lp_dual_lower_exact'])<=upper==F(cert['lp_primal_upper_exact'])
        assert lower>=0 and dy.upward((upper-lower)/max(F(1),upper))==cert['lp_relative_interval_width_upper']
        assert dy.exact_residual(A,b,C,get('LP'))==F(cert['lp_residual_exact'])<=lam
        dtmass=exact_l1(get('DT_feasible'));dtrho=dy.exact_residual(A,b,C,get('DT_feasible'))
        assert dtmass==F(cert['dtrace_feasible_mass_exact']) and dtrho==F(cert['dtrace_feasible_residual_exact'])<=lam
        assert list(map(F,cert['relative_mass_gain_interval_exact']))==[(dtmass-upper)/dtmass,(dtmass-lower)/dtmass]
        assert dy.downward((dtmass-upper)/dtmass)==cert['certified_mass_reduction_lower']
        accuracy=dtrace_accuracy_certificate(A,C,b,get('DT_raw'),lam,get('Q_A'),get('Q_C'),dy)
        lo_dt,hi_dt=map(F,accuracy['exact_dtrace_optimizer_mass_interval_exact'])
        accuracy['relative_mass_gain_vs_exact_DT_optimizer_interval_exact']=[str(1-upper/lo_dt),str(1-lower/hi_dt)]
        assert accuracy==cert['strict_dtrace_accuracy']
        cohort=table[table.replicate.eq(rep)];assert set(cohort.method)==set(names)
        ij=np.triu_indices(40,1);actual=abs(truth[ij])>1e-4
        for name,key in names.items():
            row=cohort[cohort.method.eq(name)].iloc[0];fit=get(key)
            rho=dy.exact_residual(A,b,C,fit);mass=exact_l1(fit)
            assert F(float(row.lambda_value))==lam and int(row.p)==40 and float(row.c)==2
            assert row.residual_upper==dy.upward(rho) and F(float(row.residual_upper))>=rho
            excess=max(F(0),rho-lam)
            assert row.positive_excess_upper==dy.upward(excess) and F(float(row.positive_excess_upper))>=excess
            assert bool(row.exactly_feasible)==(rho<=lam)
            assert np.isclose(float(mass),row.entrywise_mass,rtol=2e-15,atol=2e-15)
            edges=abs(fit[ij])>1e-4;tp=int((edges&actual).sum());fp=int((edges&~actual).sum());fn=int((~edges&actual).sum())
            assert (int(row.selected_edges),int(row.true_positives),int(row.false_positives),int(row.false_negatives))==(int(edges.sum()),tp,fp,fn)
            assert np.isclose(row.relative_frobenius,np.linalg.norm(fit-truth)/np.linalg.norm(truth),rtol=1e-13)
            assert np.isclose(row.support_f1,2*tp/(2*tp+fp+fn),rtol=1e-13)
            if name.startswith('Archived'):
                method='MF-FS-SDAR' if key=='PPA' else 'D-trace'
                archived=original[original.p.eq(40)&original.replicate.eq(rep)&original.method.eq(method)].iloc[0]
                assert np.isclose(row.relative_frobenius,archived.relative_frobenius,rtol=1e-9,atol=1e-11)
    print(json.dumps(dict(passed=True,read_only=True,cohort_datasets=5,metric_rows=25,
        original_PPA_and_Dtrace_retained=True,exact_input_primal_dual_certificates=True,
        LP_reference_is_PPA_convergence_evidence=False),indent=2))

if __name__=='__main__':
    if '--generate' in sys.argv:
        sys.argv.remove('--generate');main()
    else:verify()
