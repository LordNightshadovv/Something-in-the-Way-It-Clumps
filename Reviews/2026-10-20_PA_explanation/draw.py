from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse,Arc
from astropy.coordinates import SkyCoord
import astropy.units as u
O=Path(__file__).resolve().parent
c=SkyCoord(273.13762*u.deg,-17.502639*u.deg);g=c.galactic
eta=c.position_angle(g.directional_offset_by(0*u.deg,.01*u.deg).icrs).deg
P=39.6;A=28.09;B=45.97;neq=(90-eta)%360;theta0=(neq+P)%360
fig,axs=plt.subplots(1,2,figsize=(12,7));fig.patch.set_facecolor('#faf9f5')
for ax,theta,col,title in zip(axs,[theta0,P],['#c66a26','#18714d'],['E0 — original pipeline assumption','G3 — supported by the later checks']):
 ax.set_aspect('equal');ax.set(xlim=(-40,40),ylim=(-37,40));ax.axis('off');ax.set_title(title,fontsize=15,pad=18)
 for end,label,pos in [((0,32),'Galactic north',(0,35)),((32,0),'Galactic west',(32,-4)),((-32,0),'Galactic east',(-32,-4))]:
  ax.annotate('',xy=end,xytext=(0,0),arrowprops=dict(arrowstyle='->',color='#a7aaa8',lw=1));ax.text(*pos,label,ha='center',fontsize=10,color='#626765')
 ax.add_patch(Ellipse((0,0),A,B,angle=theta,facecolor=col,alpha=.10))
 ax.add_patch(Ellipse((0,0),A,B,angle=theta,fill=False,edgecolor=col,lw=2.5))
 t=np.radians(theta);va=np.array([np.cos(t),np.sin(t)]);vb=np.array([-np.sin(t),np.cos(t)])
 ax.plot(*np.array([-va*A/2,va*A/2]).T,color=col,lw=2.5);ax.plot(*np.array([-vb*B/2,vb*B/2]).T,color=col,ls=':',lw=2)
 ax.text(*(va*(A/2+3)), 'A',color=col,fontsize=14,ha='center',va='center');ax.text(*(vb*(B/2+3)),'B',color=col,fontsize=14,ha='center',va='center')
 start=neq if ax is axs[0] else 0
 if ax is axs[0]:
  v=np.array([np.cos(np.radians(neq)),np.sin(np.radians(neq))]);ax.annotate('',xy=v*32,xytext=(0,0),arrowprops=dict(arrowstyle='->',color='#4e61a4',lw=1.6));ax.text(*(v*35),'Equatorial north',ha='center',fontsize=11,color='#4e61a4')
  v=np.array([np.cos(np.radians(neq+90)),np.sin(np.radians(neq+90))]);ax.annotate('',xy=v*30,xytext=(0,0),arrowprops=dict(arrowstyle='->',color='#4e61a4',lw=1.2));ax.text(*(v*34),'Equatorial east',ha='center',fontsize=10,color='#4e61a4')
 rad=10;ax.add_patch(Arc((0,0),2*rad,2*rad,theta1=start,theta2=start+P,color=col,lw=2))
 end=np.radians(start+P);prior=np.radians(start+P-5);ax.annotate('',xy=(rad*np.cos(end),rad*np.sin(end)),xytext=(rad*np.cos(prior),rad*np.sin(prior)),arrowprops=dict(arrowstyle='->',color=col,lw=1.5))
 mid=np.radians(start+P/2);ax.text(18*np.cos(mid),18*np.sin(mid),'P = 39.6°',color=col,fontsize=12,ha='center',va='center',bbox=dict(fc='#faf9f5',ec='none',pad=2))
 ax.plot(0,0,'o',color='#222',ms=3)
fig.suptitle('Same catalog numbers, different reference direction for PA',fontsize=19,y=.98)
fig.text(.5,.12,'Both panels show the SAME Galactic-north-up sky orientation.\nC01 / clump 6671: A = 28.09″, B = 45.97″. A is the SHORTER axis; B is perpendicular.',ha='center',fontsize=12)
fig.text(.5,.035,'E0: measure P from equatorial north toward equatorial east.\nG3: measure P from Galactic west toward Galactic north. RA/Dec remain equatorial in both.',ha='center',fontsize=11)
fig.subplots_adjust(left=.04,right=.96,top=.85,bottom=.20,wspace=.24)
fig.savefig(O/'PA_conventions.png',dpi=180);fig.savefig(O/'PA_conventions.svg');print('eta',eta,'E0 angle from west',theta0,'G3',P)
