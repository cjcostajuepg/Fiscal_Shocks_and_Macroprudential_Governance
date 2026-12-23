% Experimentos de governança com o canal de títulos (FT_GOV.mod), na média a posteriori (amostra completa).
% Dynare must be on the Octave path, e.g. addpath('/usr/lib/dynare/matlab')
dynare FT_GOV noclearall nolog
addpath([pwd '/patch']); options_.noprint = 1; options_.nograph = 1;
P = load('../estimation_output/Output/FT_DSGE_estim_mean.mat'); names = cellstr(P.parameter_names); mu = P.xparam1(:);
pn = cellstr(M_.param_names); en = cellstr(M_.exo_names); nm = cellstr(M_.endo_names); ss = oo_.steady_state;
function M_ = setp(M_,n,v), M_.params(strcmp(cellstr(M_.param_names),n)) = v; end
function v = getp(M_,n), v = M_.params(strcmp(cellstr(M_.param_names),n)); end
base = M_;
for k=1:numel(names)
  n = names{k};
  if any(strcmp(n,{'dby_obs','cyg_obs','qhg_obs'})), continue
  elseif any(strcmp(en,n)), i=find(strcmp(en,n)); base.Sigma_e(i,i)=mu(k)^2;
  else, base = setp(base,n,mu(k)); end
end
base = setp(base,'omega',0.75); base = setp(base,'statute',0); base = setp(base,'phi_T',0);
% termo de dívida reescrito: om*psiF reproduz Omega*psi_B estimado em omega = 0,75
base = setp(base,'psi_LTV_B', 0.25/0.75*getp(base,'psi_LTV_B'));
base = setp(base,'psi_ups_B', 0.25/0.75*getp(base,'psi_ups_B'));
printf('psi_LTV_B (F) = %.4f  psi_ups_B (F) = %.4f\n', getp(base,'psi_LTV_B'), getp(base,'psi_ups_B'));
function [A,B,ok,dr] = sol(M_,options_,oo_)
  [dr,info] = resol(0,M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
  ok = info(1)==0; A=[];B=[];
  if ok, [A,B] = kalman_transition_matrix(dr,(1:M_.endo_nbr)',M_.nstatic+(1:M_.nspred)'); end
end
function R = irf(M_,options_,oo_,shock,sgn,vars,nm,en,ss,H)
  [A,B,ok,dr] = sol(M_,options_,oo_); R = nan(numel(vars),H); if ~ok, return; end
  e = zeros(size(B,2),1); j = find(strcmp(en,shock)); e(j) = sgn*sqrt(M_.Sigma_e(j,j));
  x = B*e; idx = cellfun(@(s) find(strcmp(nm,s)), vars); id = dr.inv_order_var(idx);
  for h=1:H, R(:,h) = 100*x(id)./ss(idx); x = A*x; end
end
vars = {'cy','LTV','upsilon','Y','by','R_B'}; H = 20;
% 1) IRFs: gasto (+1 dp) e corte do lump-sum (-1 dp), omega = 0,75, sem e com canal de títulos
f = fopen('exp_gov_irfs.csv','w'); fprintf(f,'choque,phiB,var,h,valor\n');
for ph = [0 10]
  Mx = setp(base,'phiB',ph);
  for c = {{'e_G',1,'gasto'},{'e_T',-1,'corte_tributo'}}
    c = c{1}; R = irf(Mx,options_,oo_,c{1},c{2},vars,nm,en,ss,H);
    for v=1:numel(vars), for h=1:H, fprintf(f,'%s,%g,%s,%d,%.6f\n',c{3},ph,vars{v},h,R(v,h)); end, end
  end
end
fclose(f);
% 2) Mapa omega x phiB: aperto acumulado (8 trimestres) e crédito acumulado após cada choque
W = 0:0.1:1; PH = [0 2.5 5 7.5 10 15 20];
f = fopen('exp_gov_mapa.csv','w'); fprintf(f,'choque,omega,phiB,aperto_ltv_acum8,credito_acum8,determinado\n');
for c = {{'e_G',1,'gasto'},{'e_T',-1,'corte_tributo'}}
  c = c{1};
  for w = W
    for ph = PH
      Mx = setp(setp(base,'omega',w),'phiB',ph);
      R = irf(Mx,options_,oo_,c{1},c{2},{'LTV','cy'},nm,en,ss,8);
      ok = ~any(isnan(R(:)));
      fprintf(f,'%s,%.1f,%g,%.6f,%.6f,%d\n',c{3},w,ph,-sum(R(1,:)),sum(R(2,:)),ok);
    end
  end
end
fclose(f);
disp('ok')
