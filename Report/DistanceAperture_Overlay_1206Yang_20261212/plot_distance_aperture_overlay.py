import sys, os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':11,'svg.fonttype':'none',
                     'axes.edgecolor':'#333333','axes.linewidth':0.8})
ROOT='/mnt/user-data/uploads/Multimodal_Imitation_Learning/Data/1206Yang'
OUT=sys.argv[1]
SIZES=[('2',20,'#E8619A'),('3',30,'#1F5FBF'),('4',40,'#808080')]
inc=[];anom=[];curves={}
for d,mm,col in SIZES:
    names=[l.strip() for l in open(f'/home/user/work/n{d}.txt') if l.strip()]
    curves[mm]=[]
    for n in names:
        df=pd.read_csv(f'{ROOT}/{d}/{n}/camera.csv')
        L=df['index_mcp_object_distance_mm'].to_numpy(float)
        A=df['finger_width_mm'].to_numpy(float)
        ok=(df['valid']==1).to_numpy()&(df['index_mcp_distance_valid']==1).to_numpy()&np.isfinite(L)&np.isfinite(A)
        nv=int(ok.sum()); N=len(df)
        notes=[]
        if nv==0:
            anom.append(dict(size_mm=mm,trial=n,issue='无有效帧，未绘制')); continue
        r0=int(np.argmax(ok)); L0=L[r0]
        x=np.where(ok,L/L0,np.nan); y=np.where(ok,A,np.nan)
        curves[mm].append((x,y))
        sc=sorted(set(df['size_cm'].dropna().unique().tolist()))
        dx=np.abs(np.diff(L[ok])) if nv>1 else np.array([0.])
        rec=dict(size_mm=mm,trial=n,n_frames=N,n_valid=nv,n_invalid=N-nv,
                 L0_row=r0,L0_frame=int(df['frame'].iloc[r0]),L0_segment_frame=int(df['segment_frame'].iloc[r0]) if 'segment_frame' in df else '',
                 L0_mm=round(L0,3),x_min=round(np.nanmin(x),4),x_max=round(np.nanmax(x),4),
                 d_min_mm=round(np.nanmin(y),2),d_max_mm=round(np.nanmax(y),2),max_L_jump_mm=round(dx.max(),2),
                 size_cm_in_csv=';'.join(str(s) for s in sc))
        inc.append(rec)
        if N-nv>0: notes.append(f'含{N-nv}个无效帧（曲线在此断开）')
        if r0!=0: notes.append(f'首帧无效，L0取第{r0}行')
        if rec['x_max']>1.05: notes.append(f'L/L0最大值{rec["x_max"]}（>1.05，距离先增大）')
        if rec['x_min']<0: notes.append('L/L0<0')
        if sc!=[mm/10]: notes.append(f'csv中size_cm={rec["size_cm_in_csv"]}')
        for s in notes: anom.append(dict(size_mm=mm,trial=n,issue=s))
pd.DataFrame(inc).to_csv(f'{OUT}/inclusion_list.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(anom,columns=['size_mm','trial','issue']).to_csv(f'{OUT}/anomaly_list.csv',index=False,encoding='utf-8-sig')
allx=np.concatenate([np.concatenate([c[0] for c in v]) for v in curves.values()])
ally=np.concatenate([np.concatenate([c[1] for c in v]) for v in curves.values()])
def lim(a,pad):
    lo,hi=np.nanmin(a),np.nanmax(a); p=(hi-lo)*pad; return lo-p,hi+p
XL=lim(allx,0.02); YL=lim(ally,0.03)
def draw(sel,fname,title):
    fig,ax=plt.subplots(figsize=(6.4,4.6))
    for d,mm,col in SIZES:
        if mm not in sel: continue
        for x,y in curves[mm]:
            ax.plot(x,y,color=col,lw=0.6,alpha=0.22 if len(sel)>1 else 0.3,solid_capstyle='round')
        ax.plot([],[],color=col,lw=1.8,label=f'{mm} mm (n = {len(curves[mm])})')
    ax.set_xlabel('Normalized distance $L/L_0$'); ax.set_ylabel('Grip aperture $d$ (mm)')
    ax.set_xlim(*XL); ax.set_ylim(*YL)
    ax.grid(True,color='#DDDDDD',lw=0.6); ax.set_axisbelow(True)
    ax.set_facecolor('white'); fig.patch.set_facecolor('white')
    if title: ax.set_title(title)
    ax.legend(frameon=False,loc='upper right')
    fig.tight_layout()
    fig.savefig(f'{OUT}/{fname}.png',dpi=300); fig.savefig(f'{OUT}/{fname}.svg'); plt.close(fig)
draw([20,30,40],'distance_aperture_overlay_all','')
for d,mm,col in SIZES: draw([mm],f'distance_aperture_overlay_{mm}mm','')
print({k:len(v) for k,v in curves.items()}, 'xlim',XL,'ylim',YL, 'anom',len(anom))
