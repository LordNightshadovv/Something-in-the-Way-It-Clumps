"""Reproducible teaching figures of executed v2 predicates; no catalogue scatter.
Author: Codex, 2026-10-31. Boundaries are partial views, not full classifiers.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
OUT=Path(__file__).resolve().parent
import sys
ACTUAL='--sources' in sys.argv
if ACTUAL:
    import source_overlay
    tables=source_overlay.load()
    OUT=source_overlay.OUT
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
blue='#0072B2'; orange='#D55E00'; gray='#eeeeee'
def save(fig,name):
    if ACTUAL: source_overlay.overlay(fig,name,tables)
    for ext in ['png','pdf','svg']: fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
def regions(ax,x,y,z):
    ax.pcolormesh(x,y,z,cmap=ListedColormap([gray,'#d4e8f2','#f7dfcd'] if ACTUAL else [gray,blue,orange]),vmin=0,vmax=2,shading='auto',rasterized=True)
    ax.grid(alpha=.15)
# KL14 color-only selections; published eqs 12--20, Class I first.
x=np.linspace(0,5,600);y=np.linspace(-.2,3,420);X,Y=np.meshgrid(x,y)
i=(X>2)&(X<4.5)&(Y>-.42*X+2.2)&(Y>.46*X-.9)
ii=(Y>.25)&(Y<.9*X-.25)&(Y>-1.5*X+2.1)&(Y>.46*X-.9)&(X<4.5)&~i
z=np.where(i,2,np.where(ii,1,0))
f,a=plt.subplots(figsize=(8,6));regions(a,x,y,z)
for line,label in [(-.42*x+2.2,'y = -0.42x + 2.2'),(.46*x-.9,'y = 0.46x - 0.9'),(.9*x-.25,'y = 0.9x - 0.25'),(-1.5*x+2.1,'y = -1.5x + 2.1')]:a.plot(x,line,lw=.9,label=label)
a.axhline(.25,color='black',ls=':',lw=1);a.axvline(2,color='black',ls=':',lw=1);a.axvline(4.5,color='black',ls=':',lw=1)
a.set(xlim=(0,5),ylim=(-.2,3),xlabel='x = W2 - W3 (mag)',ylabel='y = W1 - W2 (mag)',title='K&L (2014): WISE Class I / II color regions')
a.text(3,2.35,'Class I',color='white',weight='bold');a.text(2.5,.55,'Class II',color='white',weight='bold');a.legend(fontsize=8,loc='upper left')
f.text(.12,-.035,'Color predicates only; Class I takes precedence. Quality gates, earlier SFG/AGN removal,\nand later AGB veto still apply. No catalogue points or fitted loci. K&L eqs. 12–20.',fontsize=9)
save(f,'01_wise_color_regions')
# G09 phase 2, use error-adjusted axes so exact numerical predicates remain clear.
x=np.linspace(-.2,1.6,500);y=np.linspace(-.4,4,500);X,Y=np.meshgrid(x,y)
base=(X>.101)&(Y>0)&(Y>-2.85714*(X-.101)+.5)
i=base&(Y>-2.85714*(X-.401)+1.7);ii=base&~i
f,a=plt.subplots(figsize=(8,6));regions(a,x,y,np.where(i,2,np.where(ii,1,0)))
a.plot(x,-2.85714*(x-.101)+.5,'k--',lw=1,label='YSO excess boundary');a.plot(x,-2.85714*(x-.401)+1.7,'k-',lw=1,label='Class I boundary');a.axvline(.101,color='k',ls=':');a.axhline(0,color='k',ls=':')
a.set(xlim=(-.2,1.6),ylim=(-.4,4),xlabel=r'$u=([3.6]-[4.5])_0-\sigma_1$ (mag)',ylabel=r'$v=(K_s-[3.6])_0-\sigma_2$ (mag)',title='Gutermuth Phase 2: dereddened, error-adjusted colors')
a.text(.7,2.8,'Class I color condition',color='white');a.text(.28,.35,'Class II\ncolor condition',color='white');a.legend(fontsize=9)
f.text(.12,-.045,'Shown for sources satisfying the Phase 2 input gates and [3.6]₀ < 14.5.\nClass I also permits [3.6]₀ < 15; the two-dimensional color plot cannot encode that\nbrightness dependence. Boundaries are not stellar loci. G09 Appendix A.2.',fontsize=9)
save(f,'02_g09_phase2_regions')
# Actual reference loci, plus explicitly synthetic reddening example.
f,axs=plt.subplots(1,2,figsize=(12,5))
a=axs[0];h=np.linspace(.14,1.2,200)
a.plot(h,.58*h+.52,color=blue,label='CTTS reference: j₀ = 0.58h₀ + 0.52');a.plot([-.1,.14],[.6,.6],color=orange,label='Dwarf approximation: j₀ = 0.6')
a.scatter([.4,.7],[.752,1.271],c=[blue,'black'],zorder=4)
a.annotate('',xy=(.7,1.271),xytext=(.4,.752),arrowprops={'arrowstyle':'->','color':'black','lw':1.7})
a.text(.71,1.28,'Observed (synthetic)',fontsize=9);a.text(.4,.65,'Intrinsic',fontsize=9)
a.set(xlim=(-.1,1.2),ylim=(.3,1.8),xlabel=r'$H-K_s$ (mag)',ylabel=r'$J-H$ (mag)',title='With usable J: JHK reference locus');a.legend(fontsize=8,loc='upper left')
a=axs[1];t=np.linspace(.06,.8,200)
a.plot(t,1.33*t+.133,color=blue,label='YSO reference: h₀ = 1.33x₀ + 0.133');a.plot([-.1,.06],[.2,.2],color=orange,label='Dwarf approximation: h₀ = 0.2')
C=1/1.17-1/1.49;xx=.25;hh=1.33*xx+.133
a.scatter([xx,xx+C*.5],[hh,hh+.5],c=[blue,'black'],zorder=4);a.annotate('',xy=(xx+C*.5,hh+.5),xytext=(xx,hh),arrowprops={'arrowstyle':'->','color':'black','lw':1.7})
a.text(xx+C*.5+.02,hh+.5,'Observed\n(synthetic)',fontsize=9)
a.set(xlim=(-.1,.8),ylim=(0,1.6),xlabel='[3.6] - [4.5] (mag)',ylabel=r'$H-K_s$ (mag)',title='Without usable J: HK + IRAC locus');a.legend(fontsize=8,loc='upper left')
for a in axs:a.grid(alpha=.2)
f.tight_layout();f.text(.06,-.07,'Arrows show added reddening; inference runs backward toward an adopted locus. Left: E(H−Ks)=0.30, slope 1.73.\nRight: E(H−Ks)=0.50, Δx = (1/1.17−1/1.49) E(H−Ks), as implemented. Piecewise joins retain published rounding.\nReference relations are inherited from G09 Appendix A.2; these points are illustrations, not measured sources.',fontsize=9)
save(f,'03_g09_reference_loci')
# KL14 color-magnitude component of veto, not standalone contaminant diagnosis.
f,a=plt.subplots(figsize=(8,5.8));x=np.linspace(-.2,2.5,450);y=np.linspace(3,16,400);X,Y=np.meshgrid(x,y)
b1=-10/3*x+9;b2=6/7*x+5.5
z=(Y<(-10/3*X+9))|(Y<(6/7*X+5.5))
a.pcolormesh(x,y,z,cmap=ListedColormap([gray,'#f5e2d9'] if ACTUAL else [gray,'#e9b49f']),shading='auto',rasterized=True)
a.plot(x,b1,'k--',label='W1 = -(10/3)(W1-W2) + 9');a.plot(x,b2,'k-',label='W1 = (6/7)(W1-W2) + 5.5')
a.set(xlim=(-.2,2.5),ylim=(16,3),xlabel='W1 - W2 (mag)',ylabel='W1 (mag; brighter toward top)',title='K&L: color–magnitude part of the final AGB-like veto')
a.text(.8,4.2,'Rejected if either brightness inequality holds',fontsize=10);a.text(.8,11,'Not rejected by these two tests alone',fontsize=10);a.legend(loc='lower right',fontsize=9);a.grid(alpha=.15)
f.text(.12,-.035,'Applied to previously selected YSO candidates. K&L eqs. 34–35; additional W3/W4 veto\n(eqs. 36–37) is not shown. This does not distinguish spectroscopic AGB from CBe stars.',fontsize=9)
save(f,'04_wise_color_magnitude_veto')
print('Saved four figures in PNG/PDF/SVG.')
