"""Compare catalog PA hypotheses to numerical Hi-GAL 350um maps.
Map morphology fits are independent of catalog PA. No pipeline changes.
"""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--esa',action='store_true')
opt=parser.parse_args()
MAPDIR=BASE/'maps'/('esa' if opt.esa else '')
OUTDIR=BASE/'outputs'/('esa' if opt.esa else '')
OUTDIR.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                    'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})
def axial(x): return (x+90)%180-90

def analyze(row):
    data,h=fits.getdata(MAPDIR/f'{row.Name}.fits',header=True)
    w=WCS(h)
    c=SkyCoord(row.RAJ2000*u.deg,row.DEJ2000*u.deg,frame='icrs')
    cg=c.galactic
    center=SkyCoord(h['CRVAL1']*u.deg,h['CRVAL2']*u.deg,frame='galactic')
    assert center.separation(cg).arcsec<0.1,(row.Name,center,cg)
    yy,xx=np.indices(data.shape);gl,gb=w.pixel_to_world_values(xx,yy)
    coords=SkyCoord(gl*u.deg,gb*u.deg,frame='galactic')
    east,north=cg.spherical_offsets_to(coords)
    # x right = Galactic west, y up = Galactic north.
    x,y=-east.arcsec,north.arcsec
    radius=max(70.,1.25*max(row.FWHMA,row.FWHMB))
    mask=np.isfinite(data)&(np.hypot(x,y)<radius)
    assert mask.sum()>100
    X,Y=x[mask],y[mask];D=data[mask].astype(float)
    scale=np.nanpercentile(D,95)-np.nanpercentile(D,10)
    Z=(D-np.median(D))/scale
    bg=np.c_[np.ones(len(X)),X/radius,Y/radius,(X/radius)**2,X*Y/radius**2,(Y/radius)**2]
    eta=c.position_angle(cg.directional_offset_by(0*u.deg,0.01*u.deg).icrs).deg
    angles={'E0':90+row.PA-eta,'G1':row.PA+90,'G2':-row.PA,'G3':row.PA,
            'G3_PA_major':row.PA-(90 if row.FWHMA<row.FWHMB else 0)}
    # Circular resolution matching is approximate: native SPIRE350 ~25 arcsec,
    # CADE product smoothed to 37 arcsec; not an exact DR1 fit reconstruction.
    extra2=0 if opt.esa else 37.**2-25.**2
    aw,bw=np.sqrt(row.FWHMA**2+extra2),np.sqrt(row.FWHMB**2+extra2)
    sse={};amplitudes={}
    for label,angle in angles.items():
        t=np.radians(angle);aa=X*np.cos(t)+Y*np.sin(t);bb=-X*np.sin(t)+Y*np.cos(t)
        g=np.exp(-4*np.log(2)*((aa/aw)**2+(bb/bw)**2))
        design=np.column_stack([g,bg]);coef=np.linalg.lstsq(design,Z,rcond=None)[0]
        sse[label]=float(np.mean((Z-design@coef)**2))
        amplitudes[label]=float(coef[0])
    # Independent elliptical Gaussian + quadratic background; free center,
    # widths and PA. Four fixed initial orientations avoid seeding with PA.
    def residual(p,return_model=False):
        t=p[5];dx=X-p[1];dy=Y-p[2]
        aa=dx*np.cos(t)+dy*np.sin(t);bb=-dx*np.sin(t)+dy*np.cos(t)
        pred=p[0]*np.exp(-4*np.log(2)*((aa/np.exp(p[3]))**2+(bb/np.exp(p[4]))**2))+bg@p[6:]
        return pred if return_model else pred-Z
    lo=[0,-15,-15,np.log(20),np.log(20),-4*np.pi]+[-np.inf]*6
    hi=[10,15,15,np.log(160),np.log(160),4*np.pi]+[np.inf]*6
    best=None
    for initial_angle in [0,45,90,135]:
        p=[1,0,0,np.log(55),np.log(40),np.radians(initial_angle)]+[0]*6
        fit=least_squares(residual,p,bounds=(lo,hi),max_nfev=400)
        if best is None or np.sum(fit.fun**2)<np.sum(best.fun**2):best=fit
    p=best.x;w1,w2=np.exp(p[3:5]);theta=(np.degrees(p[5])+(90 if w2>w1 else 0))%180
    fitted_pa=(theta-90)%180
    pred={k:(v+(90 if row.FWHMA<row.FWHMB else 0)-90)%180 for k,v in angles.items()}
    rec=row.to_dict();rec.update(eta_deg=eta,finite_fraction=float(np.isfinite(data).mean()),
        center_error_arcsec=float(center.separation(cg).arcsec),fitted_major_pa_gal_deg=fitted_pa,
        fitted_major_fwhm=max(w1,w2),fitted_minor_fwhm=min(w1,w2),fit_ratio=max(w1,w2)/min(w1,w2),
        fit_center_shift_arcsec=float(np.hypot(p[1],p[2])),fit_nrmse=float(np.sqrt(np.mean(best.fun**2))),
        fit_radius_arcsec=radius,fit_success=bool(best.success),best_template=min(sse,key=sse.get))
    for k in angles:rec[k+'_major_pa_gal_deg']=pred[k];rec[k+'_angle_error_deg']=abs(axial(pred[k]-fitted_pa));rec[k+'_mse']=sse[k];rec[k+'_amplitude']=amplitudes[k]
    return rec,dict(data=data,x=x,y=y,angles=angles,w=w,row=row,p=p,radius=radius)

if __name__=='__main__':
    selected=pd.read_csv(BASE/'outputs/selected_sources.csv')
    recs=[];panels=[]
    for _,r in selected.iterrows():
        rec,panel=analyze(r);recs.append(rec);panels.append(panel)
        print(r.Name,rec['best_template'],{k:round(rec[k+'_angle_error_deg'],1) for k in ['E0','G1','G2','G3']},flush=True)
    out=pd.DataFrame(recs);out.to_csv(OUTDIR/'map_pa_comparison.csv',index=False)
    summary={k:{'median_abs_angle_error_deg':float(out[k+'_angle_error_deg'].median()),
                 'template_wins':int(out.best_template.eq(k).sum())} for k in ['E0','G1','G2','G3','G3_PA_major']}
    (OUTDIR/'map_summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
    for start in range(0,len(panels),6):
        subset=panels[start:start+6]
        fig,axs=plt.subplots(2,3,figsize=(12,8.9))
        for ax,panel,rec in zip(axs.flat,subset,recs[start:start+6]):
            row=panel['row'];data=panel['data'];x=panel['x'];y=panel['y']
            # Common unaltered pixel data in every hypothesis, 3 arcsec output pixels.
            xx=np.linspace(x[59,0],x[59,-1],data.shape[1]);yy=np.linspace(y[0,59],y[-1,59],data.shape[0])
            visible=data[(np.abs(x)<85)&(np.abs(y)<85)]
            ax.imshow(data,origin='lower',extent=(xx[0],xx[-1],yy[0],yy[-1]),cmap='gray_r',
                      vmin=np.nanpercentile(visible,5),vmax=np.nanpercentile(visible,99))
            tt=np.linspace(0,2*np.pi,361)
            for k,color,ls in [('E0','#C84B31','--'),('G1','#777777',':'),('G3','#1F6F5F','-')]:
                theta=np.radians(panel['angles'][k]);aa=row.FWHMA/2*np.cos(tt);bb=row.FWHMB/2*np.sin(tt)
                ax.plot(aa*np.cos(theta)-bb*np.sin(theta),aa*np.sin(theta)+bb*np.cos(theta),color=color,ls=ls,lw=1.8,label=k)
            angle=np.radians(rec['fitted_major_pa_gal_deg']+90)
            ax.plot([-35*np.cos(angle),35*np.cos(angle)],[-35*np.sin(angle),35*np.sin(angle)],color='#111111',lw=1,label='Map major axis')
            ax.set_xlim(-85,85);ax.set_ylim(-85,85);ax.set_aspect('equal');ax.set_xticks([-60,0,60]);ax.set_yticks([-60,0,60])
            ax.set_title(row.Name+'\n'+f"A={row.FWHMA:.1f}\", B={row.FWHMB:.1f}\", PA={row.PA%180:.1f}°",fontsize=10)
            ax.set_xlabel('Galactic west offset (arcsec)');ax.set_ylabel('Galactic north offset (arcsec)')
        for ax in list(axs.flat)[len(subset):]:ax.set_visible(False)
        fig.suptitle('350 μm map check: catalog ellipse orientations',x=0.06,ha='left',fontsize=16)
        handles,labels=axs.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(0.5,0.947),ncol=4,frameon=False)
        source='ESA/HSA SPIRE350 HiPS' if opt.esa else 'Hi-GAL / IRAP–CADE, smoothed to 37″'
        fig.text(.06,.024,f'Data: {source}; CDS hips2fits. Ellipse sizes are catalog FWHM.\nThe black line is an independent Gaussian-fit major axis; these are orientation checks, not photometric refits.',fontsize=9)
        fig.subplots_adjust(left=.07,right=.985,top=.86,bottom=.12,wspace=.3,hspace=.44)
        name=OUTDIR/f'pa_map_overlays_{start//6+1}'
        fig.savefig(str(name)+'.png',dpi=180);fig.savefig(str(name)+'.svg');plt.close(fig)
