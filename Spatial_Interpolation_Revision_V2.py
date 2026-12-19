"""Repeated holdout benchmark for single-band GeoTIFFs. Python 3.10+.
Run: python Spatial_Interpolation_Revision.py [--repeats 100] [--strict]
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
    global np,pd,plt,rasterio,cdist,pdist,interpolate,curve_fit,solve,comb
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import rasterio
    from scipy.spatial.distance import cdist,pdist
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
    def __init__(self,n):
        self.used=np.zeros(n,bool); self.events=[]
    def add(self,label,idx,reason=''):
        idx=np.asarray(idx,dtype=int); self.used[idx]=True
        self.events.append(dict(backup=label,pixels=len(idx),reason=str(reason)))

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
    if method=='B-spline':
        def fit(s):
            with warnings.catch_warnings():
                warnings.simplefilter('error',UserWarning)
                model=interpolate.SmoothBivariateSpline(x[:,0],x[:,1],y,kx=P['BSPLINE_KX'],ky=P['BSPLINE_KX'],s=s)
            return model.ev(q[:,0],q[:,1])
        try: return fit(None)
        except Exception as e:
            a.add('B-spline adjusted smoothing',allidx,e)
            return fit(max(1e-8,.01*np.var(y)*len(y)))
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
        except (ValueError,RuntimeError) as e: a.add('Initial variogram parameters',allidx,e); pars=init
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
        if len(bad): a.add('Training mean',bad,'nonfinite prediction'); z[bad]=y.mean()
        return z
    except ImportError: raise
    except (TypeError, AttributeError) as e:
        if method=='MARS': raise ImportError(f'MARS API/runtime compatibility error: {e}') from e
        a.add('Training mean',np.arange(len(q)),repr(e)); return np.full(len(q),y.mean())
    except Exception as e:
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

def run_scenario(name,path,out,repeats,unavailable):
    out.mkdir(parents=True,exist_ok=True)
    with rasterio.open(path) as src:
        if src.count!=1: raise ValueError(f'{path}: expected one band, got {src.count}')
        a=src.read(1,masked=True).astype('float64').filled(np.nan); profile=src.profile.copy(); tr=src.transform
        if tr.b!=0 or tr.d!=0 or tr.a<=0 or tr.e>=0: raise ValueError('Expected north-up raster with positive x and negative y pixel step')
        extent=(src.bounds.left,src.bounds.right,src.bounds.bottom,src.bounds.top)
    h,w=a.shape; y=a.ravel(); valid=np.flatnonzero(np.isfinite(y)); n=len(valid)
    anchors=np.unique([0,w-1,(h-1)*w,h*w-1,((h-1)//2)*w+(w-1)//2])
    if len(anchors)!=5 or not np.isin(anchors,valid).all(): raise ValueError(f'{name}: all five required anchor pixels must be distinct and valid')
    nt=int(round(n*RATIO)); pool=np.setdiff1d(valid,anchors)
    if nt<5 or nt>=n: raise ValueError('Invalid sample size')
    # Pixel-centre coordinates in raster CRS; common translation/scale preserves distance ratios.
    rr,cc=np.indices((h,w)); xy=np.column_stack([tr.c+(cc.ravel()+.5)*tr.a,tr.f+(rr.ravel()+.5)*tr.e]); xy-=xy[anchors[0]]; xy/=min(abs(tr.a),abs(tr.e))
    if profile.get('crs') and profile['crs'].is_geographic: print('WARNING: geographic CRS; distances use angular coordinates, not metres.')
    active=[m for m in METHODS if m not in unavailable]; pred={m:np.full((repeats,h*w),np.nan) for m in active}; records=[]; events=[]; samples=[]
    print(f'{name}: {h}x{w}, valid={n}, training={nt}, testing={n-nt}',flush=True)
    for r in range(repeats):
        rng=np.random.default_rng(SEED+r); train=np.sort(np.r_[anchors,rng.choice(pool,nt-5,replace=False)]); test=np.setdiff1d(valid,train); samples.append(train)
        for m in METHODS:
            row=dict(scenario=name,repeat=r+1,seed=SEED+r,method=m,n_train=nt,n_test=len(test),rmse=np.nan,seconds=np.nan,backup_pixels=0,backup_run=0,status='unavailable')
            if m in active:
                audit=Audit(len(test)); start=time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always'); z=run_prediction(m,xy[train],y[train],xy[test],audit)
                    row.update(seconds=time.perf_counter()-start,rmse=np.sqrt(np.mean((z-y[test])**2)),status='backup' if audit.used.any() else 'primary',backup_pixels=int(audit.used.sum()),backup_run=int(audit.used.any()))
                    pred[m][r,test]=z
                    for ev in audit.events: events.append(dict(scenario=name,repeat=r+1,method=m,**ev))
                    for warning in caught: events.append(dict(scenario=name,repeat=r+1,method=m,backup='WARNING ONLY',pixels=0,reason=str(warning.message)))
                except ImportError as e:
                    row.update(status='dependency_error'); events.append(dict(scenario=name,repeat=r+1,method=m,backup='NONE',pixels=0,reason=str(e)))
            records.append(row)
        print(f'{name}: repeat {r+1}/{repeats}; backup runs this repeat={sum(t["backup_run"] for t in records[-len(METHODS):])}',flush=True)
        pd.DataFrame(records).to_csv(out/'run_metrics.csv',index=False)
    df=pd.DataFrame(records); pd.DataFrame(events,columns=['scenario','repeat','method','backup','pixels','reason']).to_csv(out/'backup_events.csv',index=False)
    np.savez_compressed(out/'sampling_indices.npz',train=np.array(samples),anchors=anchors,valid=valid)
    summary=df.groupby('method',sort=False).agg(mean_rmse=('rmse','mean'),sd_rmse=('rmse','std'),mean_seconds=('seconds','mean'),completed_runs=('rmse','count'),backup_runs=('backup_run','sum'),backup_pixels=('backup_pixels','sum'))
    summary['backup_run_pct']=100*summary.backup_runs/summary.completed_runs.replace(0,np.nan)
    summary['backup_pixel_pct']=100*summary.backup_pixels/(summary.completed_runs*(n-nt)).replace(0,np.nan)
    summary['primary_only_mean_rmse']=df[df.status=='primary'].groupby('method').rmse.mean(); summary.to_csv(out/'summary.csv')
    fig,ax=plt.subplots(figsize=(10,4.5)); colors=plt.get_cmap('tab10').colors
    for i,m in enumerate(METHODS):
        vals=df.loc[df.method==m,'rmse'].dropna().values
        if len(vals):
            ax.boxplot([vals],positions=[i],widths=.6,patch_artist=True,showmeans=True,meanprops=dict(marker='o',markerfacecolor='black',markeredgecolor='white',markersize=6),boxprops=dict(facecolor=colors[i],alpha=.65),medianprops=dict(color='black'))
        else: ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center')
    ax.set_xticks(range(10),METHODS,rotation=30); ax.set_ylabel('RMSE'); ax.set_title(name+' | Overall accuracy (dot = mean)'); ax.grid(axis='y',alpha=.2); savefig(fig,out/'01_overall_rmse')
    fig,ax=plt.subplots(figsize=(10,4.5)); vals=summary.reindex(METHODS).mean_seconds
    ax.bar(range(10),vals,color=colors); ax.set_xticks(range(10),METHODS,rotation=30); ax.set_ylabel('Mean elapsed time (s)'); ax.set_title(name+' | Computational cost'); ax.grid(axis='y',alpha=.2)
    for i,v in enumerate(vals):
        if np.isfinite(v): ax.annotate(f'{v:.3g}',(i,v),ha='center',va='bottom',fontsize=8)
        else: ax.text(i,.02,'N/A',transform=ax.get_xaxis_transform(),ha='center')
    savefig(fig,out/'02_runtime')
    layers={k:{} for k in ['rmse','lower','upper','width','count','contains_truth']}
    profile.update(driver='GTiff',count=1,dtype='float64',nodata=np.nan,compress='deflate')
    for m,z in pred.items():
        count=np.isfinite(z).sum(axis=0); seen=count>0; rmse=np.full(h*w,np.nan); rmse[seen]=np.sqrt(np.nansum((z[:,seen]-y[seen])**2,axis=0)/count[seen]); lo=np.full(h*w,np.nan); hi=lo.copy(); eligible=count>=2
        if eligible.any(): lo[eligible],hi[eligible]=np.nanpercentile(z[:,eligible],[2.5,97.5],axis=0)
        coverage=np.full(h*w,np.nan); coverage[eligible]=((y[eligible]>=lo[eligible])&(y[eligible]<=hi[eligible])).astype(float)
        count=count.astype(float); count[~np.isfinite(y)]=np.nan
        for k,v in zip(layers,[rmse,lo,hi,hi-lo,count,coverage]):
            image=v.reshape(h,w); layers[k][m]=image
            with rasterio.open(out/f'{m}_{k}.tif','w',**profile) as dst: dst.write(image,1)
        np.savez_compressed(out/f'{m}_holdout_predictions.npz',predictions=z)
    maps(layers['rmse'],name+' | Spatial holdout RMSE','RMSE',out/'03_spatial_rmse',extent)
    maps(layers['width'],name+' | 95% empirical prediction interval width','Upper minus lower',out/'04_interval_width',extent)
    bounds=[v[np.isfinite(v)] for k in ('lower','upper') for v in layers[k].values() if np.isfinite(v).any()]
    if bounds:
        low=min(v.min() for v in bounds); high=max(v.max() for v in bounds)
        for k,num in [('lower','05'),('upper','06')]: maps(layers[k],name+' | 95% empirical interval '+k,k+' bound',out/f'{num}_interval_{k}',extent,'viridis',low,high)
    maps(layers['count'],name+' | Number of holdout predictions','Count',out/'07_prediction_count',extent,'viridis',0,repeats)
    print(summary.to_string(),flush=True)
    return df

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--repeats',type=int,default=REPEATS); p.add_argument('--strict',action='store_true'); args=p.parse_args()
    if args.repeats<2: p.error('At least two repetitions required')
    unavailable,versions=dependencies(args.strict); initialise(); mars_preflight(unavailable,args.strict)
    root=args.root; out=root/'Interpolation_Revision_Results'; out.mkdir(parents=True,exist_ok=True)
    files={k:root/v for k,v in SCENARIOS.items()} if SCENARIOS else {v.stem:v for v in sorted(root.iterdir()) if v.is_file() and v.suffix.lower() in ('.tif','.tiff')}
    if not files: raise SystemExit('No TIFF files in root; set SCENARIOS or --root.')
    print('Scenario mapping:',files,flush=True)
    (out/'experiment_config.json').write_text(json.dumps(dict(parameters=PARAMS,mars_implementation={'distribution':'mars-earth','import':'pymars.Earth','max_terms':PARAMS['MARS_MAX_TERMS'],'max_degree':2,'minspan_alpha':.5,'endspan_alpha':.5,'allow_linear':True,'penalty':3.0,'smooth':'not supported by 1.0.4','thresh':'not exposed by 1.0.4','pruning':'internal GCV'},ratio=RATIO,repeats=args.repeats,seed=SEED,dependencies=versions,unavailable=unavailable,files={k:str(v) for k,v in files.items()}),indent=2),encoding='utf-8')
    frames=[]
    for name,path in files.items(): frames.append(run_scenario(name,path,out/name,args.repeats,unavailable))
    pd.concat(frames,ignore_index=True).to_csv(out/'all_scenarios_metrics.csv',index=False)

if __name__=='__main__': main()
