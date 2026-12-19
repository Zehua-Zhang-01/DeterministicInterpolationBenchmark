"""Repeated holdout benchmark for single-band GeoTIFFs. Python 3.10+.
Run: python Spatial_Interpolation_Final.py [--scenario Case3_Abrupt_Boundary] [--repeats 2]
Default: nearest valid anchors, 100 repeats, strict dependencies, training-only B-spline CV.
Outputs go to a NEW directory; earlier results are not overwritten.
"""
import argparse, importlib, json, time, warnings, sys
from pathlib import Path
from importlib.metadata import version as package_version

ROOT = Path(r'C:\Numerical interpolation\Revision R1')
# Optional explicit mapping: {'Scenario 1 - Global smooth trend': 'filename.tif', ...}
SCENARIOS = {}
REPEATS = 100
RATIO = .05
SEED = 42
BSPLINE_ALPHAS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)
BSPLINE_FOLDS = 5
PRIMARY_THRESHOLD = 90.0
OUTPUT_FOLDER = "Interpolation_Final_Results"
# Defaults below are explicit assumptions: original config.py was not supplied.
PARAMS = dict(IDW_POWER=2, BSPLINE_KX=3, RBF_KERNEL='thin_plate_spline',
              LPI_K_NEIGHBORS=30, MARS_MAX_TERMS=30, KRIGING_VARIOGRAM_MODEL='spherical',
              CHEBYSHEV_DEGREE=(5,5), BEZIER_DEGREE=5)
METHODS = ['Linear','Cubic','Chebyshev','Bezier','B-spline','RBF','LPI','MARS','IDW','Kriging']

def dependencies(strict=False):
    required = {'numpy':'numpy','scipy':'scipy','pandas':'pandas','matplotlib':'matplotlib','rasterio':'rasterio'}
    optional = {'sklearn':('scikit-learn','LPI'),'statsmodels':('statsmodels','LPI'),'pymars':('mars-earth','MARS')}
    missing = {}; unavailable = {}; versions = {}
    for name,pkg in required.items():
        try:
            mod=importlib.import_module(name); versions[name]=getattr(mod,'__version__','unknown')
        except Exception as e: missing[name]=f'{pkg}: {e}'
    for name,(pkg,method) in optional.items():
        try:
            mod=importlib.import_module(name); versions[name]=getattr(mod,'__version__','unknown')
            if name=='pymars':
                from pymars import Earth
                versions['mars-earth']=package_version('mars-earth')
            if name=='statsmodels': from statsmodels.regression.linear_model import WLS
            if name=='sklearn': from sklearn.neighbors import NearestNeighbors
        except Exception as e: unavailable[method]=unavailable.get(method,'')+f'{pkg}: {e}; '
    print('Python:',sys.executable,'\nDependencies:',versions,flush=True)
    for k,v in {**missing,**unavailable}.items(): print('UNAVAILABLE:',k,v,flush=True)
    if missing or (strict and unavailable): raise SystemExit('Install required packages in the active Python environment; no substitutions made.')
    return unavailable,versions

# Imports occur after dependency checks in main.
def initialise():
    global np,pd,plt,rasterio,cdist,pdist,interpolate,curve_fit,solve,comb,ConvexHull
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import rasterio
    from scipy.spatial.distance import cdist,pdist
    from scipy.spatial import ConvexHull
    from scipy import interpolate
    from scipy.optimize import curve_fit
    from scipy.linalg import solve
    from scipy.special import comb
    plt.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':10,'pdf.fonttype':42})
    try:
        cfg=importlib.import_module('spatialinterpbench.config')
        for k in PARAMS: PARAMS[k]=getattr(cfg,k,PARAMS[k])
        print('Loaded available original configuration values.')
    except ImportError: print('Original config unavailable; using documented PARAMS defaults.')

# mars-earth 1.0.4 Earth supports these parameters. The original py-earth
# thresh, smooth, enable_pruning arguments are not exposed in this API.
# GCV pruning is part of Earth.fit; cubic smoothing is not requested.
def mars_model():
    from pymars import Earth
    return Earth(max_terms=PARAMS['MARS_MAX_TERMS'], max_degree=2,
                 minspan_alpha=.5, endspan_alpha=.5, allow_linear=True,
                 penalty=3.0)

def mars_preflight(unavailable, strict):
    if 'MARS' in unavailable:
        return
    try:
        rng=np.random.default_rng(12345)
        x=rng.uniform(0, 10, size=(80,2))
        y=np.sin(x[:,0]/2)+np.maximum(x[:,1]-4,0)
        q=rng.uniform(0,10,size=(8,2))
        z=np.asarray(mars_model().fit(x,y).predict(q),float).reshape(-1)
        if len(z)!=len(q) or not np.isfinite(z).all():
            raise ValueError('Invalid MARS smoke-test predictions')
        print('MARS preflight: fit and predict OK (mars-earth).',flush=True)
    except Exception as e:
        unavailable['MARS']=f'mars-earth fit/predict preflight failed: {e!r}'
        print('UNAVAILABLE: MARS:',unavailable['MARS'],flush=True)
        if strict:
            raise SystemExit('MARS preflight failed; no substitution made.')

class Audit:
    def __init__(self,n,anchor_positions=None,seed=SEED):
        self.used=np.zeros(n,bool)
        self.cross=np.zeros(n,bool)
        self.within=np.zeros(n,bool)
        self.events=[]; self.cv=[]; self.details={}
        self.anchor_positions=np.asarray([] if anchor_positions is None else anchor_positions,dtype=int)
        self.seed=seed; self.selection_seconds=0.0
    def add(self,label,idx,reason='',kind='cross'):
        idx=np.asarray(idx,dtype=int)
        self.used[idx]=True
        if kind=='cross': self.cross[idx]=True
        elif kind=='within': self.within[idx]=True
        else: raise ValueError(kind)
        self.events.append(dict(backup=label,pixels=len(idx),reason=str(reason),kind=kind))
    def note(self,label,reason='',kind='diagnostic'):
        self.events.append(dict(backup=label,pixels=0,reason=str(reason),kind=kind))


def bspline_predict(x,y,q,a):
    """Scale-relative smoothing; five-fold CV on outer training data only.
    Fixed anchors stay in each CV training fold; only random samples are held out.
    Reject FITPACK UserWarnings and nonfinite output. Never substitute another model.
    """
    degree=int(PARAMS['BSPLINE_KX']); n=len(y)
    a.details.update(bspline_selected_alpha=np.nan,bspline_final_alpha=np.nan,
                     bspline_s=np.nan,bspline_n_coeff=np.nan,bspline_knots_x=np.nan,
                     bspline_knots_y=np.nan,bspline_sse_ratio=np.nan,bspline_attempts=0)
    def fit(xf,yf,xp,alpha):
        # Isotropic XY scaling preserves geometry; Z standardisation makes s dimensionless.
        lo=xf.min(axis=0); scale=float(np.ptp(xf,axis=0).max())
        if scale<=0 or len(yf)<(degree+1)**2: raise ValueError('Insufficient spline support')
        mu=float(yf.mean()); sd=float(yf.std()); scale_z=sd if sd>0 else 1.0
        t=(xf-lo)/scale; u=(xp-lo)/scale; v=(yf-mu)/scale_z
        target=alpha*len(yf) if sd>0 else 0.0
        # For a constant response the exact constant spline is attainable with positive s.
        target=max(target,1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter('error',UserWarning)
            warnings.simplefilter('error',RuntimeWarning)
            model=interpolate.SmoothBivariateSpline(t[:,0],t[:,1],v,kx=degree,ky=degree,s=target)
            z=model.ev(u[:,0],u[:,1])*scale_z+mu
        residual=float(model.get_residual())
        if not np.isfinite(z).all() or not np.isfinite(model.get_coeffs()).all() or not np.isfinite(residual):
            raise ValueError('Nonfinite spline output or coefficients')
        if residual>target*1.002:
            raise ValueError(f'FITPACK smoothing constraint not met: residual/target={residual/target:.6g}')
        kx,ky=model.get_knots()
        return z,dict(bspline_s=target*scale_z**2,bspline_n_coeff=len(model.get_coeffs()),
                      bspline_knots_x=len(kx),bspline_knots_y=len(ky),bspline_sse_ratio=residual/target)
    # Validation folds are identical across candidate alphas within a repetition.
    random_positions=np.setdiff1d(np.arange(n),a.anchor_positions)
    rng=np.random.default_rng(a.seed+100000)
    folds=np.array_split(rng.permutation(random_positions),min(BSPLINE_FOLDS,len(random_positions))) if len(random_positions)>=2 else []
    scores=[]; start=time.perf_counter()
    try:
        for alpha in BSPLINE_ALPHAS:
            sse=0.; count=0; errors=[]
            for j,val in enumerate(folds):
                tr=np.setdiff1d(np.arange(n),val)
                try:
                    z,_=fit(x[tr],y[tr],x[val],alpha)
                    err=float(np.sum((z-y[val])**2))
                    if not np.isfinite(err): raise ValueError('Nonfinite CV error')
                    sse+=err; count+=len(val)
                except Exception as e:
                    errors.append(f'fold {j+1}: {e!s}')
            ok=bool(len(folds)) and not errors and count==len(random_positions)
            score=float(np.sqrt(sse/count)) if ok else np.nan
            a.cv.append(dict(alpha=alpha,cv_rmse=score,successful_folds=len(folds)-len(errors),
                             total_folds=len(folds),validation_pixels=count,valid_candidate=ok,
                             reasons=' | '.join(errors)))
            if ok: scores.append((score,alpha))
    finally:
        a.selection_seconds=time.perf_counter()-start
    if scores:
        selected=min(scores)[1]; a.details['bspline_selected_alpha']=selected
        candidates=[alpha for alpha in BSPLINE_ALPHAS if alpha>=selected]
    else:
        # If no candidate validates, attempt the most smoothed spline; count as within-method backup.
        candidates=[BSPLINE_ALPHAS[-1]]
        a.add('B-spline conservative smoothing',np.arange(len(q)),
              'No candidate completed all internal validation folds',kind='within')
    for alpha in candidates:
        a.details['bspline_attempts']+=1
        try:
            z,details=fit(x,y,q,alpha)
            a.details.update(details,bspline_final_alpha=alpha)
            return z
        except Exception as e:
            a.add('B-spline smoothing retry',np.arange(len(q)),f'alpha={alpha}: {e!s}',kind='within')
    a.note('B-spline failed','No valid final spline; predictions left NaN',kind='failure')
    return np.full(len(q),np.nan)

def idw(x,y,q,power=2):
    out=[]
    for start in range(0,len(q),512):
        d=cdist(q[start:start+512],x)
        w=1/np.maximum(d,1e-12)**power
        out.append((w@y)/w.sum(axis=1))
    return np.concatenate(out)

def predict(method,x,y,q,a):
    P=PARAMS; n=len(q); allidx=np.arange(n)
    if method=='IDW': return idw(x,y,q,P['IDW_POWER'])
    if method in ('Linear','Cubic'):
        cls=interpolate.LinearNDInterpolator if method=='Linear' else interpolate.CloughTocher2DInterpolator
        z=cls(x,y)(q); bad=np.flatnonzero(~np.isfinite(z))
        if method=='Cubic' and len(bad):
            a.add('Linear',bad,'nonfinite cubic prediction')
            z[bad]=interpolate.LinearNDInterpolator(x,y)(q[bad]); bad=np.flatnonzero(~np.isfinite(z))
        if len(bad):
            a.add('Nearest neighbour',bad,'nonfinite triangulation prediction')
            z[bad]=interpolate.NearestNDInterpolator(x,y)(q[bad])
        return z
    if method in ('Chebyshev','Bezier'):
        lo=x.min(axis=0); span=x.max(axis=0)-lo
        def design(t):
            u,v=((t-lo)/span).T
            if method=='Chebyshev':
                dx,dy=P['CHEBYSHEV_DEGREE']; U=np.polynomial.chebyshev.chebvander(2*u-1,dx); V=np.polynomial.chebyshev.chebvander(2*v-1,dy)
            else:
                d=P['BEZIER_DEGREE']; j=np.arange(d+1)
                U=comb(d,j)*u[:,None]**j*(1-u[:,None])**(d-j)
                V=comb(d,j)*v[:,None]**j*(1-v[:,None])**(d-j)
            return (U[:,:,None]*V[:,None,:]).reshape(len(t),-1)
        return design(q)@np.linalg.lstsq(design(x),y,rcond=None)[0]
    if method=='B-spline': return bspline_predict(x,y,q,a)
    if method=='RBF':
        k=P['RBF_KERNEL']; kw={}
        if k in ('multiquadric','inverse_multiquadric','gaussian','inverse_quadratic'): kw['epsilon']=max(float(pdist(x).mean()),1e-12)
        return interpolate.RBFInterpolator(x,y,kernel=k,smoothing=0,neighbors=min(50,len(x)),**kw)(q)
    if method=='MARS':
        model=mars_model()
        return model.fit(x,y).predict(q)
    if method=='LPI':
        from sklearn.neighbors import NearestNeighbors
        from statsmodels.regression.linear_model import WLS
        d,ix=NearestNeighbors(n_neighbors=min(P['LPI_K_NEIGHBORS'],len(x))).fit(x).kneighbors(q)
        z=np.empty(n)
        for i,(dist,ids) in enumerate(zip(d,ix)):
            u,v=(x[ids]-q[i]).T; X=np.column_stack([np.ones(len(ids)),u,v,u*u,u*v,v*v]); w=(1-(dist/max(dist.max(),1e-12))**3)**3
            try:
                if np.linalg.matrix_rank(X*np.sqrt(w[:,None]))<6: raise ValueError('rank deficient local quadratic')
                z[i]=WLS(y[ids],X,weights=w).fit().params[0]
            except (ValueError,np.linalg.LinAlgError) as e:
                a.add('Local IDW power 1',[i],e); z[i]=np.average(y[ids],weights=1/(dist+1e-10))
        return z
    if method=='Kriging':
        # Same ordinary kriging equations; solve once using symmetry, not once per pixel.
        d=pdist(x); g=.5*pdist(y[:,None])**2; edges=np.linspace(0,np.percentile(d,75),16)
        h=[]; gamma=[]
        for l,r in zip(edges[:-1],edges[1:]):
            mask=(d>=l)&(d<r)
            if mask.any(): h.append((l+r)/2); gamma.append(g[mask].mean())
        if len(h)<3:
            a.add('IDW power 1',allidx,'insufficient variogram bins'); return idw(x,y,q,1)
        h=np.array(h); gamma=np.array(gamma)
        def variogram(h,nug,sill,rng):
            t=h/rng
            if P['KRIGING_VARIOGRAM_MODEL']=='spherical': val=nug+sill*np.where(t<=1,1.5*t-.5*t**3,1)
            else: val=nug+sill*(1-np.exp(-t))
            return np.where(h==0,0,val)
        init=[max(0,gamma.min()),max(1e-8,np.ptp(gamma)),max(1,h.max()*.3)]
        try: pars=curve_fit(variogram,h,gamma,p0=init,bounds=([0,1e-8,.1],[np.inf]*3),maxfev=5000)[0]
        except (ValueError,RuntimeError) as e: a.add('Initial variogram parameters',allidx,e,kind='within'); pars=init
        A=np.ones((len(x)+1,len(x)+1)); A[-1,-1]=0; A[:-1,:-1]=variogram(cdist(x,x),*pars)+np.eye(len(x))*1e-10
        try: alpha=solve(A,np.r_[y,0.],assume_a='sym')
        except np.linalg.LinAlgError as e: a.add('IDW power 1',allidx,e); return idw(x,y,q,1)
        return np.concatenate([variogram(cdist(q[i:i+512],x),*pars)@alpha[:-1]+alpha[-1] for i in range(0,n,512)])
    raise ValueError(method)

def run_prediction(method,x,y,q,a):
    try:
        z=np.asarray(predict(method,x,y,q,a),float).reshape(-1)
        if len(z)!=len(q): raise ValueError('wrong prediction shape')
        bad=np.flatnonzero(~np.isfinite(z))
        if len(bad) and method!='B-spline': a.add('Training mean',bad,'nonfinite prediction'); z[bad]=y.mean()
        return z
    except ImportError: raise
    except (TypeError, AttributeError) as e:
        if method=='B-spline':
            a.note('B-spline failed',repr(e),kind='failure'); return np.full(len(q),np.nan)
        if method=='MARS': raise ImportError(f'MARS API/runtime compatibility error: {e}') from e
        a.add('Training mean',np.arange(len(q)),repr(e)); return np.full(len(q),y.mean())
    except Exception as e:
        if method=='B-spline':
            a.note('B-spline failed',repr(e),kind='failure'); return np.full(len(q),np.nan)
        a.add('Training mean',np.arange(len(q)),repr(e)); return np.full(len(q),y.mean())

def savefig(fig,path):
    for ext in ('png','pdf'): fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

def maps(arrays,title,label,path,extent, cmap='magma',vmin=0,vmax=None):
    finite=[a[np.isfinite(a)] for a in arrays.values() if np.isfinite(a).any()]
    if not finite: return
    if vmax is None: vmax=max(float(a.max()) for a in finite)
    if vmax<=vmin: vmax=vmin+1e-12
    fig,axs=plt.subplots(2,5,figsize=(16,7),layout='constrained')
    cm=plt.get_cmap(cmap).copy(); cm.set_bad('#dedede')
    for ax,m in zip(axs.flat,METHODS):
        if m in arrays:
            im=ax.imshow(arrays[m],extent=extent,origin='upper',cmap=cm,vmin=vmin,vmax=vmax,interpolation='nearest')
        else: ax.text(.5,.5,'Unavailable',ha='center',transform=ax.transAxes)
        ax.set_title(m); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.75,label=label); fig.suptitle(title)
    savefig(fig,path)

def read_scenario_raster(path):
    with rasterio.open(path) as src:
        if src.count!=1: raise ValueError(f'{path}: expected one band, got {src.count}')
        a=src.read(1,masked=True).astype('float64').filled(np.nan); profile=src.profile.copy(); tr=src.transform
        if tr.b!=0 or tr.d!=0 or tr.a<=0 or tr.e>=0: raise ValueError('Expected north-up raster with positive x and negative y pixel step')
        extent=(src.bounds.left,src.bounds.right,src.bounds.bottom,src.bounds.top)
    return a,profile,tr,extent

def choose_anchors(name,a,tr,policy):
    h,w=a.shape; valid=np.flatnonzero(np.isfinite(a.ravel()))
    targets=[('top_left',0,0),('top_right',0,w-1),('bottom_left',h-1,0),
             ('bottom_right',h-1,w-1),('centre',(h-1)//2,(w-1)//2)]
    nominal=[r*w+c for _,r,c in targets]
    if h<2 or w<2 or len(set(nominal))!=5 or len(valid)<5:
        raise ValueError(f'{name}: cannot define five distinct anchors on this raster')
    valid_set=set(valid.tolist())
    # Reserve all valid nominal anchors before replacing invalid targets.
    reserved={i for i in nominal if i in valid_set}; chosen=set(reserved)
    rows,cols=np.divmod(valid,w); records=[]; selected=[]
    for (label,r,c),i in zip(targets,nominal):
        if i in valid_set:
            j=i
        else:
            if policy=='strict':
                raise ValueError(f'{name}: invalid nominal anchor {label} at row={r}, col={c}. Use --anchor-policy nearest to select a valid substitute explicitly.')
            candidates=~np.isin(valid,list(chosen))
            ids=np.flatnonzero(candidates)
            if not len(ids): raise ValueError(f'{name}: no unused valid pixel for {label}')
            # Distance in the same native coordinate space as the V2 model.
            d2=((rows[ids]-r)*abs(tr.e))**2+((cols[ids]-c)*abs(tr.a))**2
            j=int(valid[ids[np.argmin(d2)]])
            chosen.add(j)
        rr,cc=divmod(j,w); distance=float(np.hypot((rr-r)*abs(tr.e),(cc-c)*abs(tr.a)))
        records.append(dict(scenario=name,anchor=label,nominal_row=r,nominal_col=c,
                            nominal_valid=i in valid_set,selected_row=rr,selected_col=cc,
                            selected_flat_index=j,replaced=j!=i,distance_native_crs=distance,
                            distance_pixels=float(np.hypot(rr-r,cc-c))))
        selected.append(j)
    anchors=np.array(selected,dtype=int)
    if len(np.unique(anchors))!=5 or not np.isin(anchors,valid).all(): raise RuntimeError('Anchor selection invariant failed')
    print(pd.DataFrame(records).to_string(index=False),flush=True)
    if any(r['replaced'] for r in records): print(f'WARNING: {name}: invalid nominal anchors replaced; full convex-hull coverage is not guaranteed.',flush=True)
    return anchors,valid,records

def run_scenario(name,path,out,repeats,unavailable,anchor_policy='nearest'):
    out.mkdir(parents=True,exist_ok=True)
    a,profile,tr,extent=read_scenario_raster(path)
    h,w=a.shape; y=a.ravel()
    anchors,valid,anchor_records=choose_anchors(name,a,tr,anchor_policy); n=len(valid)
    pd.DataFrame(anchor_records).to_csv(out/'anchor_points.csv',index=False)
    nt=int(round(n*RATIO)); pool=np.setdiff1d(valid,anchors)
    if nt<5 or nt>=n: raise ValueError('Invalid sample size')
    # Pixel-centre coordinates in raster CRS; common translation/scale preserves distance ratios.
    rr,cc=np.indices((h,w)); xy=np.column_stack([tr.c+(cc.ravel()+.5)*tr.a,tr.f+(rr.ravel()+.5)*tr.e]); xy-=xy[anchors[0]]; xy/=min(abs(tr.a),abs(tr.e))
    if profile.get('crs') and profile['crs'].is_geographic: print('WARNING: geographic CRS; distances use angular coordinates, not metres.')
    active=[m for m in METHODS if m not in unavailable]
    pred={m:np.full((repeats,h*w),np.nan) for m in active}
    # 0 = not a holdout; 1 = unadjusted method; 2 = within-method adjustment;
    # 3 = cross-method substitute; 4 = failed/unavailable holdout prediction.
    provenance={m:np.zeros((repeats,h*w),dtype=np.uint8) for m in METHODS}
    records=[]; events=[]; samples=[]; cv_records=[]
    print(f'{name}: {h}x{w}, valid={n}, training={nt}, testing={n-nt}',flush=True)
    for r in range(repeats):
        rng=np.random.default_rng(SEED+r); train=np.sort(np.r_[anchors,rng.choice(pool,nt-5,replace=False)]); test=np.setdiff1d(valid,train); samples.append(train)
        # Half-space test for all methods; diagnostic only, outside timing.
        hull=ConvexHull(xy[train]); eq=hull.equations
        outside=int(np.count_nonzero(np.any(xy[test]@eq[:,:2].T+eq[:,2]>1e-8,axis=1)))
        for m in METHODS:
            row=dict(scenario=name,repeat=r+1,seed=SEED+r,method=m,n_train=nt,n_test=len(test),
                     outside_hull_pixels=outside,outside_hull_pct=100*outside/len(test),
                     rmse=np.nan,same_method_rmse=np.nan,seconds=np.nan,selection_seconds=np.nan,
                     fit_predict_seconds=np.nan,backup_pixels=0,backup_run=0,within_method_pixels=0,
                     cross_method_pixels=0,primary_pixels=0,same_method_pixels=0,failed_pixels=len(test),
                     status='unavailable')
            provenance[m][r,test]=4
            if m in active:
                audit=Audit(len(test),np.flatnonzero(np.isin(train,anchors)),SEED+r); start=time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always'); z=run_prediction(m,xy[train],y[train],xy[test],audit)
                    elapsed=time.perf_counter()-start
                    good=np.isfinite(z); cross=good&audit.cross; within=good&audit.within&~audit.cross
                    primary=good&~audit.cross&~audit.within; same=primary|within
                    code=np.full(len(test),4,dtype=np.uint8); code[primary]=1; code[within]=2; code[cross]=3
                    provenance[m][r,test]=code; pred[m][r,test]=np.where(good,z,np.nan)
                    backup_pixels=int((within|cross).sum()); failed=int((~good).sum())
                    row.update(seconds=elapsed,selection_seconds=audit.selection_seconds,
                               fit_predict_seconds=max(0.,elapsed-audit.selection_seconds),
                               rmse=float(np.sqrt(np.mean((z-y[test])**2))) if good.all() else np.nan,
                               same_method_rmse=float(np.sqrt(np.mean((z[same]-y[test][same])**2))) if same.any() else np.nan,
                               status='failed' if failed==len(test) else 'partial_failure' if failed else 'backup' if backup_pixels else 'primary',
                               backup_pixels=backup_pixels,backup_run=int(audit.used.any()),within_method_pixels=int(within.sum()),
                               cross_method_pixels=int(cross.sum()),primary_pixels=int(primary.sum()),same_method_pixels=int(same.sum()),failed_pixels=failed)
                    for warning in caught: audit.note('WARNING ONLY',str(warning.message),kind='warning')
                except ImportError as e:
                    row.update(status='dependency_error',seconds=time.perf_counter()-start)
                    audit.note('Dependency error',str(e),kind='failure')
                row.update(audit.details)
                events.extend(dict(scenario=name,repeat=r+1,method=m,**ev) for ev in audit.events)
                cv_records.extend(dict(scenario=name,repeat=r+1,seed=SEED+r,**ev) for ev in audit.cv)
            records.append(row)
        print(f'{name}: repeat {r+1}/{repeats}; backup runs={sum(t["backup_run"] for t in records[-len(METHODS):])}; B-spline alpha={next((t.get("bspline_final_alpha",np.nan) for t in records[-len(METHODS):] if t["method"]=="B-spline"),np.nan)}',flush=True)
        pd.DataFrame(records).to_csv(out/'run_metrics.csv',index=False)
    df=pd.DataFrame(records)
    pd.DataFrame(events,columns=['scenario','repeat','method','backup','pixels','reason','kind']).to_csv(out/'backup_events.csv',index=False)
    pd.DataFrame(cv_records,columns=['scenario','repeat','seed','alpha','cv_rmse','successful_folds','total_folds','validation_pixels','valid_candidate','reasons']).to_csv(out/'bspline_cv_diagnostics.csv',index=False)
    df[df.method=='B-spline'].to_csv(out/'bspline_run_diagnostics.csv',index=False)
    np.savez_compressed(out/'sampling_indices.npz',train=np.array(samples),anchors=anchors,valid=valid)
    summary=df.groupby('method',sort=False).agg(mean_rmse=('rmse','mean'),sd_rmse=('rmse','std'),mean_seconds=('seconds','mean'),mean_selection_seconds=('selection_seconds','mean'),mean_fit_predict_seconds=('fit_predict_seconds','mean'),completed_runs=('rmse','count'),backup_runs=('backup_run','sum'),backup_pixels=('backup_pixels','sum'),within_method_pixels=('within_method_pixels','sum'),cross_method_pixels=('cross_method_pixels','sum'),primary_pixels=('primary_pixels','sum'),same_method_pixels=('same_method_pixels','sum'),failed_pixels=('failed_pixels','sum'),requested_pixels=('n_test','sum'))
    summary['backup_run_pct']=100*summary.backup_runs/repeats
    for key in ['backup','within_method','cross_method','primary','same_method','failed']:
        summary[key+'_pixel_pct']=100*summary[key+'_pixels']/summary.requested_pixels
    summary['meets_90pct_same_method']=summary.same_method_pixel_pct>=PRIMARY_THRESHOLD
    summary['primary_only_mean_rmse']=df[df.status=='primary'].groupby('method').rmse.mean()
    summary['same_method_mean_rmse']=df.groupby('method').same_method_rmse.mean()
    summary.to_csv(out/'summary.csv')
    df[['scenario','repeat','seed','outside_hull_pixels','outside_hull_pct']].drop_duplicates().to_csv(out/'hull_diagnostics.csv',index=False)
    for m,row in summary.iterrows():
        if not row.meets_90pct_same_method: print(f'WARNING: {name} {m}: same-method coverage {row.same_method_pixel_pct:.2f}% < {PRIMARY_THRESHOLD:.0f}%; interpret benchmark with caution.',flush=True)
    fig,ax=plt.subplots(figsize=(10,4.5)); colors=plt.get_cmap('tab10').colors
    for i,m in enumerate(METHODS):
        vals=df.loc[df.method==m,'rmse'].dropna().values
        if len(vals):
            ax.boxplot([vals],positions=[i],widths=.6,patch_artist=True,showmeans=True,meanprops=dict(marker='o',markerfacecolor='black',markeredgecolor='white',markersize=6),boxprops=dict(facecolor=colors[i],alpha=.65),medianprops=dict(color='black'))
        else: ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center')
    ax.set_xticks(range(10),[f'{m}*' if not summary.loc[m,'meets_90pct_same_method'] else m for m in METHODS],rotation=30); ax.set_ylabel('RMSE'); ax.set_title(name+' | Overall accuracy (dot = mean)'); ax.grid(axis='y',alpha=.2);
    if not summary.meets_90pct_same_method.all(): fig.text(.5,.005,'* Less than 90% of requested holdouts predicted by the named method.',ha='center',fontsize=8)
    for i,m in enumerate(METHODS):
        done=int(summary.loc[m,'completed_runs'])
        if 0<done<repeats: ax.text(i,.98,f'n={done}/{repeats}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=8)
    savefig(fig,out/'01_overall_rmse')
    fig,ax=plt.subplots(figsize=(10,4.5)); vals=summary.reindex(METHODS).mean_seconds
    fit=summary.reindex(METHODS).mean_fit_predict_seconds; sel=summary.reindex(METHODS).mean_selection_seconds
    ax.bar(range(10),fit,color=colors,label='Fitting + prediction + numerical retries'); ax.bar(range(10),sel,bottom=fit,color='#777777',hatch='///',label='Parameter selection (CV)'); ax.legend(fontsize=8); ax.set_xticks(range(10),METHODS,rotation=30); ax.set_ylabel('Mean elapsed time (s)'); ax.set_title(name+' | Computational cost'); ax.grid(axis='y',alpha=.2)
    for i,v in enumerate(vals):
        if np.isfinite(v): ax.annotate(f'{v:.3g}',(i,v),ha='center',va='bottom',fontsize=8)
        else: ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center')
    savefig(fig,out/'02_runtime')
    layers={k:{} for k in ['rmse','lower','upper','width','count','contains_truth','same_method_pct']}
    profile.update(driver='GTiff',count=1,dtype='float64',nodata=np.nan,compress='deflate')
    for m,z in pred.items():
        count=np.isfinite(z).sum(axis=0); seen=count>0; rmse=np.full(h*w,np.nan); rmse[seen]=np.sqrt(np.nansum((z[:,seen]-y[seen])**2,axis=0)/count[seen]); lo=np.full(h*w,np.nan); hi=lo.copy(); eligible=count>=2
        if eligible.any(): lo[eligible],hi[eligible]=np.nanpercentile(z[:,eligible],[2.5,97.5],axis=0)
        coverage=np.full(h*w,np.nan); coverage[eligible]=((y[eligible]>=lo[eligible])&(y[eligible]<=hi[eligible])).astype(float)
        codes=provenance[m]; requested=(codes>0).sum(axis=0); same=((codes==1)|(codes==2)).sum(axis=0); pct=np.full(h*w,np.nan); np.divide(100.*same,requested,out=pct,where=requested>0)
        count=count.astype(float); count[~np.isfinite(y)]=np.nan
        for k,v in zip(layers,[rmse,lo,hi,hi-lo,count,coverage,pct]):
            image=v.reshape(h,w); layers[k][m]=image
            with rasterio.open(out/f'{m}_{k}.tif','w',**profile) as dst: dst.write(image,1)
        np.savez_compressed(out/f'{m}_holdout_predictions.npz',predictions=z,provenance=provenance[m])
    maps(layers['rmse'],name+' | Spatial holdout RMSE','RMSE',out/'03_spatial_rmse',extent)
    maps(layers['width'],name+' | 95% empirical prediction interval width','Upper minus lower',out/'04_interval_width',extent)
    bounds=[v[np.isfinite(v)] for k in ('lower','upper') for v in layers[k].values() if np.isfinite(v).any()]
    if bounds:
        low=min(v.min() for v in bounds); high=max(v.max() for v in bounds)
        for k,num in [('lower','05'),('upper','06')]: maps(layers[k],name+' | 95% empirical interval '+k,k+' bound',out/f'{num}_interval_{k}',extent,'viridis',low,high)
    maps(layers['count'],name+' | Number of holdout predictions','Count',out/'07_prediction_count',extent,'viridis',0,repeats)
    maps(layers['same_method_pct'],name+' | Same-method prediction coverage','Percent of requested holdouts',out/'08_same_method_coverage',extent,'viridis',0,100)
    np.savez_compressed(out/'prediction_provenance.npz',**provenance)
    print(summary.to_string(),flush=True)
    return df

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--repeats',type=int,default=REPEATS); p.add_argument('--strict',dest='strict',action='store_true',default=True); p.add_argument('--allow-missing',dest='strict',action='store_false',help='Explicitly skip unavailable methods; never substitute for missing dependencies'); p.add_argument('--scenario',action='append',help='Exact scenario name (repeat flag to select multiple)'); p.add_argument('--anchor-policy',choices=['strict','nearest'],default='nearest',help='Default: nearest valid replacements for invalid anchors'); p.add_argument('--inspect-anchors',action='store_true',help='Inspect selected TIFF anchor positions without running interpolation'); args=p.parse_args()
    if args.repeats<2: p.error('At least two repetitions required')
    unavailable,versions=dependencies(args.strict and not args.inspect_anchors); initialise()
    if not args.inspect_anchors: mars_preflight(unavailable,args.strict)
    root=args.root; out=root/OUTPUT_FOLDER; out=out if args.repeats==REPEATS else out/f'test_{args.repeats}_repeats'; out.mkdir(parents=True,exist_ok=True)
    files={k:root/v for k,v in SCENARIOS.items()} if SCENARIOS else {v.stem:v for v in sorted(root.iterdir()) if v.is_file() and v.suffix.lower() in ('.tif','.tiff')}
    if not files: raise SystemExit('No TIFF files in root; set SCENARIOS or --root.')
    if args.scenario:
        unknown=set(args.scenario)-set(files)
        if unknown: p.error(f'Unknown scenarios: {sorted(unknown)}; available: {list(files)}')
        files={k:files[k] for k in dict.fromkeys(args.scenario)}
    print('Scenario mapping:',files,flush=True)
    # Validate all selected geometries before starting expensive repetitions.
    for name,path in files.items():
        a,profile,tr,extent=read_scenario_raster(path)
        choose_anchors(name,a,tr,args.anchor_policy)
    if args.inspect_anchors: return
    config_name='experiment_config_selected.json' if args.scenario else 'experiment_config.json'
    (out/config_name).write_text(json.dumps(dict(parameters=PARAMS,mars_implementation={'distribution':'mars-earth','import':'pymars.Earth','max_terms':PARAMS['MARS_MAX_TERMS'],'max_degree':2,'minspan_alpha':.5,'endspan_alpha':.5,'allow_linear':True,'penalty':3.0,'smooth':'not supported by 1.0.4','thresh':'not exposed by 1.0.4','pruning':'internal GCV'},bspline_alphas=BSPLINE_ALPHAS,bspline_folds=BSPLINE_FOLDS,bspline_cv='outer training only; fixed anchors in every fitting fold; pooled validation RMSE; reject warning/nonfinite candidates',primary_threshold_pct=PRIMARY_THRESHOLD,provenance_codes={'0':'not holdout','1':'unadjusted','2':'within-method adjustment','3':'cross-method substitute','4':'failed or unavailable'},ratio=RATIO,repeats=args.repeats,seed=SEED,anchor_policy=args.anchor_policy,dependencies=versions,unavailable=unavailable,files={k:str(v) for k,v in files.items()}),indent=2),encoding='utf-8')
    frames=[]
    for name,path in files.items(): frames.append(run_scenario(name,path,out/name,args.repeats,unavailable,args.anchor_policy))
    pd.concat(frames,ignore_index=True).to_csv(out/('selected_scenarios_metrics.csv' if args.scenario else 'all_scenarios_metrics.csv'),index=False)

if __name__=='__main__': main()
