% Contrafactuais do DSGE de governança (FT_GOV.mod), média a posteriori, amostra completa 1995T1-2019T4.
% (a) histórico: mesmos choques suavizados, omega = 0,75 (estimado) vs. omega = 0 (estatutário)
% (b) histórico com canal de títulos: omega = 0,75 com phiB = 10 (e statute = 1 como referência)
% (c) estresse fiscal: sequência de choques de gasto e de corte de tributo (8 trimestres) que eleva a dívida
% (d) perda / volatilidade por omega x phiB  (apêndice)
% (e) decomposição de variância do hiato de crédito por grupo de choques (apêndice)
% Dynare must be on the Octave path, e.g. addpath('/usr/lib/dynare/matlab')
pkg load control
dynare FT_GOV noclearall nolog
addpath([pwd '/patch']); options_.noprint = 1; options_.nograph = 1;
P = load('../estimation_output/Output/FT_DSGE_estim_mean.mat'); names = cellstr(P.parameter_names); mu = P.xparam1(:);
S = load('../estimation_output/Output/FT_DSGE_estim_results.mat'); sh = S.oo_.SmoothedShocks.Mean; sv = S.oo_.SmoothedVariables.Mean;
en = cellstr(M_.exo_names); nm = cellstr(M_.endo_names); ss = oo_.steady_state;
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
base = setp(base,'psi_LTV_B', 0.25/0.75*getp(base,'psi_LTV_B'));
base = setp(base,'psi_ups_B', 0.25/0.75*getp(base,'psi_ups_B'));
function [A,B,ok,dr] = sol(M_,options_,oo_)
  [dr,info] = resol(0,M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
  ok = info(1)==0; A=[];B=[];
  if ok, [A,B] = kalman_transition_matrix(dr,(1:M_.endo_nbr)',M_.nstatic+(1:M_.nspred)'); end
end
function Z = simula(M_,options_,oo_,E,vars,nm,ss)
  % E: T x nexo choques (unidades do modelo); retorna desvio % do estado estacionário
  [A,B,ok,dr] = sol(M_,options_,oo_); T = size(E,1); Z = nan(T,numel(vars)); if ~ok, return; end
  idx = cellfun(@(s) find(strcmp(nm,s)), vars); id = dr.inv_order_var(idx);
  x = zeros(size(A,1),1);
  for t=1:T, x = A*x + B*E(t,:)'; Z(t,:) = 100*x(id)'./ss(idx)'; end
end
T = numel(sh.e_G); E = zeros(T,numel(en));
for j=1:numel(en), E(:,j) = sh.(en{j})(:); end
vars = {'cy','LTV','upsilon','by','Y','R_B','b_I','c_I'};

% ---------- sensibilidade ao peso de referência (parecer II): preserva (1-w0)*psi estimado
ps0 = getp(base,'psi_LTV'); pu0 = getp(base,'psi_ups'); pB0 = getp(base,'psi_LTV_B'); puB0 = getp(base,'psi_ups_B');
% pB0, puB0 já estão como 0,25/0,75 * estimado (calibração da referência 0,75)
f = fopen('contra_sens.csv','w'); fprintf(f,'w0,cenario,t,cy,LTV\n');
for w0 = [0.25 0.5 0.625 0.75 0.8]
  Mx = base;
  Mx = setp(Mx,'psi_LTV', ps0*0.25/(1-w0)); Mx = setp(Mx,'psi_ups', pu0*0.25/(1-w0));
  Mx = setp(Mx,'psi_LTV_B', pB0*0.75/w0);   Mx = setp(Mx,'psi_ups_B', puB0*0.75/w0);
  for c = {{'referencia',w0},{'estatutario',0}}
    c = c{1}; My = setp(Mx,'omega',c{2});
    Z = simula(My,options_,oo_,E,{'cy','LTV'},nm,ss);
    for t=1:T, fprintf(f,'%.3f,%s,%d,%.6f,%.6f\n',w0,c{1},t,Z(t,1),Z(t,2)); end
  end
end
fclose(f); disp('ok sens')
