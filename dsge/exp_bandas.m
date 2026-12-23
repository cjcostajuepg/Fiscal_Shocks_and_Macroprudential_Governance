% Dynare must be on the Octave path, e.g. addpath('/usr/lib/dynare/matlab')
dynare FT_DSGE noclearall nolog
addpath([pwd '/patch']); options_.noprint = 1; options_.nograph = 1;
P = load('../estimation_output/earlier_run/post_completa_mean.mat'); names = cellstr(P.parameter_names); mu = P.xparam1(:); S = (P.SIGMA+P.SIGMA')/2;
pn = cellstr(M_.param_names); en = cellstr(M_.exo_names); nm = cellstr(M_.endo_names); ss = oo_.steady_state;
base = M_;
base.params(strcmp(pn,'omega')) = 0.75; base.params(strcmp(pn,'statute')) = 0; base.params(strcmp(pn,'phi_T')) = 0;
function M_ = aplica(M_,names,x)
  pn = cellstr(M_.param_names); en = cellstr(M_.exo_names);
  for k=1:numel(names)
    n = names{k};
    if any(strcmp(n,{'dby_obs','cyg_obs','qhg_obs'})), continue
    elseif any(strcmp(en,n)), i=find(strcmp(en,n)); M_.Sigma_e(i,i)=x(k)^2;
    elseif any(strcmp(pn,n)), M_.params(strcmp(pn,n)) = x(k);
    else, error(['parametro desconhecido: ' n]); end
  end
end
function ok = valido(names,x)
  ok = true;
  for k=1:numel(names)
    n=names{k}; v=x(k);
    if (strncmp(n,'e_',2) || any(strcmp(n,{'dby_obs','cyg_obs','qhg_obs'}))) && v<=0, ok=false; end
    if any(strcmp(n,{'rho_R','a_hab','rho_LTV','rho_ups','rho_A','rho_i','rho_h','rho_P','rho_mk'})) && (v<=0||v>=1), ok=false; end
    if any(strcmp(n,{'gam_G','gam_tau','gam_T'})) && (v<0.01||v>0.995), ok=false; end
    if strcmp(n,'phi_G') && (v<-1||v>-0.01), ok=false; end
    if strcmp(n,'phi_tau') && (v<0||v>1), ok=false; end
    if any(strcmp(n,{'phi_pi','phi_y','kappa_i','kappa_p'})) && v<=0, ok=false; end
  end
end
function M_ = setp(M_,n,v), M_.params(strcmp(cellstr(M_.param_names),n)) = v; end
function [A,B,ok,dr] = sol(M_,options_,oo_)
  [dr,info] = resol(0,M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
  ok = info(1)==0; A=[];B=[];
  if ok, [A,B] = kalman_transition_matrix(dr,(1:M_.endo_nbr)',M_.nstatic+(1:M_.nspred)'); end
end
function [sd,ok] = dps(M_,options_,oo_,vars,nm,ss)
  [A,B,ok,dr] = sol(M_,options_,oo_); sd = nan(1,numel(vars)); if ~ok, return; end
  G = B*M_.Sigma_e*B'; Ak = A;
  for it=1:80, G = G + Ak*G*Ak'; Ak = Ak*Ak; if max(abs(Ak(:)))<1e-14, break; end, end
  idx = cellfun(@(s) find(strcmp(nm,s)), vars); id = dr.inv_order_var(idx);
  sd = sqrt(diag(G(id,id)))'./abs(ss(idx))'*100;
end
randn('seed',20261208); L = chol(S,'lower');
ND = 300; W = 0:0.1:1; H = 24;
SDc = nan(ND,numel(W),2); SDy = SDc; SDb = SDc; SDp = SDc;
ivars = {'Y','by','cy','LTV','upsilon','q_h'}; regs = {{}, {'psi_LTV_B',-1,'psi_ups_B',1}, {'psi_LTV_B',-1,'psi_ups_B',1,'statute',1}};
IRF = nan(ND,numel(regs),numel(ivars),H);
d = 0; tent = 0;
while d < ND && tent < 5*ND
  tent++; x = mu + L*randn(numel(mu),1);
  if ~valido(names,x), continue; end
  Md = aplica(base,names,x);
  [~,ok] = sol(Md,options_,oo_); if ~ok, continue; end
  d++;
  for w=1:numel(W)
    for r=1:2
      M2 = setp(Md,'omega',W(w)); if r==2, M2=setp(M2,'psi_LTV_B',-1); M2=setp(M2,'psi_ups_B',1); end
      s = dps(M2,options_,oo_,{'cy','Y','by','pi'},nm,ss); SDc(d,w,r)=s(1); SDy(d,w,r)=s(2); SDb(d,w,r)=s(3); SDp(d,w,r)=s(4);
    end
  end
  for r=1:numel(regs)
    M2 = Md; a = regs{r}; for k=1:2:numel(a), M2=setp(M2,a{k},a{k+1}); end
    [A,B,ok,dr] = sol(M2,options_,oo_); if ~ok, continue; end
    e = zeros(M2.exo_nbr,1); i=find(strcmp(en,'e_T')); e(i) = -sqrt(M2.Sigma_e(i,i));
    y = zeros(M2.endo_nbr,H); y(:,1)=B*e; for h=2:H, y(:,h)=A*y(:,h-1); end; y=y(dr.inv_order_var,:);
    for v=1:numel(ivars), j=find(strcmp(nm,ivars{v})); IRF(d,r,v,:) = 100*y(j,:)/abs(ss(j)); end
  end
  if mod(d,25)==0, printf('%d draws (%d tentativas)\n',d,tent); fflush(stdout); end
end
printf('draws validos: %d de %d tentativas\n',d,tent);
SDc=SDc(1:d,:,:); SDy=SDy(1:d,:,:); SDb=SDb(1:d,:,:); SDp=SDp(1:d,:,:); IRF=IRF(1:d,:,:,:);
save('-v7','bandas_post.mat','SDc','SDy','SDb','SDp','IRF','W','ivars','d','tent');
% ---- grade de bem-estar ampliada na media posterior ----
Mm = aplica(base,names,mu);
gl = -3:0.5:1; gu = -4:0.5:3; pesos = [0.5 0.5; 0.5 1.0; 0.25 0.25];
Lg = nan(numel(gl),numel(gu),3);
for a=1:numel(gl), for b=1:numel(gu)
  M2 = setp(Mm,'psi_LTV_B',gl(a)); M2 = setp(M2,'psi_ups_B',gu(b));
  [s,ok] = dps(M2,options_,oo_,{'pi','Y','cy'},nm,ss);
  if ok, for p=1:3, Lg(a,b,p) = (4*s(1))^2 + pesos(p,1)*s(2)^2 + pesos(p,2)*s(3)^2; end, end
end, end
s0 = dps(Mm,options_,oo_,{'pi','Y','cy'},nm,ss);
L0 = arrayfun(@(p) (4*s0(1))^2 + pesos(p,1)*s0(2)^2 + pesos(p,2)*s0(3)^2, 1:3);
save('-v7','grade_bemestar.mat','Lg','gl','gu','pesos','L0');
fid=fopen('bemestar_resultados.txt','w');
for p=1:3
  Lp = Lg(:,:,p); [m,k]=min(Lp(:)); [a,b]=ind2sub(size(Lp),k);
  fprintf(fid,'ly=%.2f lc=%.2f: perda estimada=%.3f; otima psi_LTV_B=%.1f psi_ups_B=%.1f perda=%.3f (%.2f%%); NaN=%d de %d\n',pesos(p,1),pesos(p,2),L0(p),gl(a),gu(b),m,100*(m/L0(p)-1),sum(isnan(Lp(:))),numel(Lp));
end
fclose(fid);
