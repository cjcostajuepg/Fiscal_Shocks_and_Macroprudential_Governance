import numpy as np, scipy.io as sio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C1,C2,C3='#257de0','#f47230','#00b894'; TXT='#191919'; TX2='#666666'; GRID='#e6e6e6'
plt.rcParams.update({'font.size':9,'axes.edgecolor':TX2,'axes.labelcolor':TXT,'xtick.color':TX2,'ytick.color':TX2,
  'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,'lines.linewidth':2,'font.family':'DejaVu Sans'})
O='../paper_en/figures/'; T='../paper_en/tables/'
from matplotlib.ticker import FuncFormatter
VF=FuncFormatter(lambda x,p: (f'{x:g}').replace('-','−'))
def virg(ax): ax.xaxis.set_major_formatter(VF); ax.yaxis.set_major_formatter(VF)
b=sio.loadmat('bandas_post.mat',squeeze_me=True); W=b['W']; S=b['SDc']
# ---------- F1: volatilidade do credito x omega ----------
fig,ax=plt.subplots(figsize=(6.2,3.8))
for r,c,ls,lab in [(0,C1,'-','Estimated rule')]:
    q=np.nanpercentile(S[:,:,r],[5,50,95],axis=0)
    ax.fill_between(W,q[0],q[2],color=c,alpha=0.15,lw=0); ax.plot(W,q[1],color=c,ls=ls)
    ax.text(W[-2]+0.01,q[1][-2],lab,color=TXT,fontsize=8.5,va='center',ha='right' if r==0 else 'left',
            transform=ax.transData) if False else None
ax.axvline(0.75,color=TX2,lw=0.8,ls=':'); ax.text(0.755,ax.get_ylim()[1]*0.97 if False else 33,'US (ω$_{mp}$ = 0.75)',color=TX2,fontsize=8,va='top')
q0=np.nanpercentile(S[:,0,0],50); ax.plot([0],[q0],'o',ms=7,color=C1,mec='white',mew=2,zorder=5)
ax.annotate('no Treasury weight\n= statutory rule',(0,q0),(0.06,12),fontsize=8,color=TX2,arrowprops=dict(arrowstyle='-',color=TX2,lw=0.6))
ax.set_xlabel('ω: Treasury weight in macroprudential decisions'); ax.set_ylabel('Std. dev. of the credit gap\n(% of steady state)')
ax.set_xlim(0,1); ax.set_ylim(0,36); virg(ax)
from matplotlib.lines import Line2D

ax.text(1.0,-0.2,'Median and 90% band over 300 posterior draws (normal approximation to the MCMC chain).',transform=ax.transAxes,ha='right',fontsize=7,color=TX2)
fig.tight_layout(); fig.savefig(O+'fig_omega_volatility.pdf'); plt.close()
# ---------- F3: prioris x posteriores ----------
def ld(p): return sio.loadmat(p,squeeze_me=True,struct_as_record=False)['oo_']
oc,os_=ld('../estimation_output/Output/FT_DSGE_estim_results.mat'),ld('../estimation_output/earlier_run/post_semcrise_results.mat')
from scipy import stats
pri={'psi_LTV':stats.norm(-1,1),'psi_LTV_B':stats.norm(0,.5),'psi_ups':stats.norm(1,1),'psi_ups_B':stats.norm(0,.5),
     'phi_G':stats.truncnorm((-1+0.2)/0.1,(-0.01+0.2)/0.1,loc=-0.2,scale=0.1),'phi_tau':stats.truncnorm((0-0.1)/0.1,(1-0.1)/0.1,loc=0.1,scale=0.1)}
tit={'psi_LTV':'ψ$_{LTV}$ (credit)','psi_LTV_B':'ψ$_{LTV,B}$ (debt)','psi_ups':'ψ$_{υ}$ (credit)','psi_ups_B':'ψ$_{υ,B}$ (debt)','phi_G':'φ$_G$','phi_tau':'φ$_τ$'}
fig,axs=plt.subplots(2,3,figsize=(7.0,4.2))
for a,(p,d) in zip(axs.flat,pri.items()):
    gc=getattr(oc.posterior_density.parameters,p); gs=getattr(os_.posterior_density.parameters,p)
    lo=min(gc[:,0].min(),gs[:,0].min()); hi=max(gc[:,0].max(),gs[:,0].max()); x=np.linspace(lo-0.3*(hi-lo),hi+0.3*(hi-lo),300)
    a.plot(x,d.pdf(x),color=TX2,lw=1.2,ls='--',label='Prior')
    a.plot(gc[:,0],gc[:,1],color=C1,label='Posterior, 1995–2019'); a.plot(gs[:,0],gs[:,1],color=C2,ls='-.',label='Posterior, 2008Q3–2012Q4 missing')
    if p.endswith('_B'): a.axvline(0,color=TX2,lw=0.6)
    a.set_title(tit[p],fontsize=9,loc='left',color=TXT); a.set_yticks([])
for a in axs.flat: a.xaxis.set_major_formatter(VF)
hh,ll=axs[0,0].get_legend_handles_labels(); fig.legend(hh,ll,frameon=False,fontsize=8,loc='lower center',ncol=3)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(O+'fig_priors_posteriors.pdf'); plt.close()
# ---------- Tabela de posteriores ----------
lab=[('rho_R','\\rho_R'),('phi_pi','\\phi_\\pi'),('phi_y','\\phi_y'),('a_hab','a'),('kappa_i','\\kappa_i'),('kappa_p','\\kappa_p'),
 ('gam_G','\\gamma_G'),('phi_G','\\phi_G'),('gam_tau','\\gamma_\\tau'),('phi_tau','\\phi_\\tau'),('gam_T','\\gamma_T'),
 ('rho_LTV','\\rho_{LTV}'),('psi_LTV','\\psi_{LTV}'),('psi_LTV_B','\\psi_{LTV,B}'),('rho_ups','\\rho_{\\upsilon}'),('psi_ups','\\psi_{\\upsilon}'),('psi_ups_B','\\psi_{\\upsilon,B}'),
 ('rho_A','\\rho_A'),('rho_i','\\rho_i'),('rho_h','\\rho_h'),('rho_P','\\rho_P'),('rho_mk','\\rho_{mk}')]
pri_txt={'rho_R':'B(0.75; 0.10)','phi_pi':'G(1.80; 0.25)','phi_y':'G(0.125; 0.05)','a_hab':'B(0.70; 0.10)','kappa_i':'G(5; 2)','kappa_p':'G(30; 10)',
 'gam_G':'B(0.70; 0.10)$^\\dagger$','phi_G':'N($-$0.20; 0.10)$^\\dagger$','gam_tau':'B(0.70; 0.10)$^\\dagger$','phi_tau':'N(0.10; 0.10)$^\\dagger$','gam_T':'B(0.70; 0.10)$^\\dagger$',
 'rho_LTV':'B(0.80; 0.10)$^\\dagger$','psi_LTV':'N($-$1; 1)','psi_LTV_B':'N(0; 0.5)','rho_ups':'B(0.80; 0.10)$^\\dagger$','psi_ups':'N(1; 1)','psi_ups_B':'N(0; 0.5)',
 'rho_A':'B(0.80; 0.10)','rho_i':'B(0.50; 0.20)','rho_h':'B(0.80; 0.10)','rho_P':'B(0.50; 0.20)','rho_mk':'B(0.80; 0.10)'}
def f(x): return f'{x:.2f}'.replace('-','$-$')
linhas=[]; csv=['parametro,priori,media_completa,hpd5_completa,hpd95_completa,media_semcrise,hpd5_semcrise,hpd95_semcrise']
for p,t in lab:
    v=[getattr(o.posterior_mean.parameters,p) for o in (oc,os_)]; lo=[getattr(o.posterior_hpdinf.parameters,p) for o in (oc,os_)]; hi=[getattr(o.posterior_hpdsup.parameters,p) for o in (oc,os_)]
    linhas.append(f'${t}$ & {pri_txt[p]} & {f(v[0])} & [{f(lo[0])}; {f(hi[0])}] & {f(v[1])} & [{f(lo[1])}; {f(hi[1])}] \\\\')
    csv.append(f'{p},{pri_txt[p]},{v[0]:.4f},{lo[0]:.4f},{hi[0]:.4f},{v[1]:.4f},{lo[1]:.4f},{hi[1]:.4f}')
md=[getattr(o.MarginalDensity,'ModifiedHarmonicMean') for o in (oc,os_)]
tex=['\\begin{table}[htbp]\\centering\\small','\\caption{Priors and posteriors: United States, 1995Q1--2019Q4}\\label{tab:post}','\\setlength{\\tabcolsep}{3pt}\\footnotesize\\begin{tabular}{llcccc}','\\hline',
 'Parameter & Prior & \\multicolumn{2}{c}{Full sample} & \\multicolumn{2}{c}{2008Q3--2012Q4 missing}\\\\',' & & Mean & 90\\% HPD & Mean & 90\\% HPD\\\\','\\hline']+linhas+[
 '\\hline',f'Log marginal data density (MHM) & & \\multicolumn{{2}}{{c}}{{{md[0]:.1f}}} & \\multicolumn{{2}}{{c}}{{{md[1]:.1f}}}\\\\','\\hline',
 '\\multicolumn{6}{p{0.95\\linewidth}}{\\footnotesize Notes: B = beta, G = gamma, N = normal (mean; standard deviation). $^\\dagger$ truncated prior (passive fiscal region; smoothing $\\le 0.995$ and $\\rho \\le 0.97$ in the macroprudential rules). $\\omega = 0.75$ (US value of $\\omega_{mp}$) and $\\phi_T = 0$ fixed. Two chains of 250,000 draws, 30\\% burn-in; acceptance 41.5\\% (full sample) and 34\\% (excluding the crisis).}\\\\',
 '\\end{tabular}','\\end{table}']
open(T+'tab_posteriors.tex','w').write('\n'.join(tex)); open(T+'tab_posteriors.csv','w').write('\n'.join(csv))
print('ok', md)
