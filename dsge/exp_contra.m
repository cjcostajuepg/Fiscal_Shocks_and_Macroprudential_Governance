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
% ---------- (a) e (b): históricos
cen = {{'estimado',0.75,0,0},{'estatutario',0,0,0},{'phiB10',0.75,10,0},{'phiB20',0.75,20,0}};
f = fopen('contra_hist.csv','w'); fprintf(f,'cenario,t,%s\n',strjoin(vars,','));
for c = cen
  c = c{1}; Mx = setp(setp(setp(base,'omega',c{2}),'phiB',c{3}),'statute',c{4});
  Z = simula(Mx,options_,oo_,E,vars,nm,ss);
  for t=1:T, fprintf(f,'%s,%d%s\n',c{1},t,sprintf(',%.6f',Z(t,:))); end
end
fclose(f);
% hiato de crédito suavizado (validação do baseline)
icy = find(strcmp(nm,'cy'));
f = fopen('contra_suav.csv','w'); fprintf(f,'t,cy_suav\n');
for t=1:T, fprintf(f,'%d,%.6f\n',t,100*(sv.cy(t)/ss(icy)-1)); end, fclose(f);
% ---------- (c) estresse fiscal: 8 trimestres de +1 dp de gasto e -1 dp de lump-sum
H = 40; Es = zeros(H,numel(en)); jG = find(strcmp(en,'e_G')); jT = find(strcmp(en,'e_T'));
Es(1:8,jG) = sqrt(base.Sigma_e(jG,jG)); Es(1:8,jT) = -sqrt(base.Sigma_e(jT,jT));
cen = {{'estatutario',0,0},{'estimado',0.75,0},{'phiB10',0.75,10},{'phiB20',0.75,20}};
f = fopen('contra_estresse.csv','w'); fprintf(f,'cenario,t,%s\n',strjoin(vars,','));
for c = cen
  c = c{1}; Mx = setp(setp(base,'omega',c{2}),'phiB',c{3});
  Z = simula(Mx,options_,oo_,Es,vars,nm,ss);
  for t=1:H, fprintf(f,'%s,%d%s\n',c{1},t,sprintf(',%.6f',Z(t,:))); end
end
fclose(f);
% ---------- (d) volatilidade e (e) decomposição de variância
grp = {{'fiscal',{'e_G','e_tau','e_T'}},{'monetario',{'e_m'}},{'macroprudencial',{'e_LTV','e_ups'}},...
       {'habitacao e credito',{'e_h','e_mk'}},{'oferta e demanda',{'e_A','e_i','e_P'}}};
vv = {'cy','Y','pi','by','LTV','c_I','R_B'};
f = fopen('contra_momentos.csv','w'); fprintf(f,'omega,phiB,var,dp_total%s\n',sprintf(',%s',strjoin(cellfun(@(g) g{1},grp,'uni',0),',')));
for w = [0 0.25 0.5 0.75 1]
  for ph = [0 10]
    Mx = setp(setp(base,'omega',w),'phiB',ph);
    [A,B,ok,dr] = sol(Mx,options_,oo_); if ~ok, continue; end
    idx = cellfun(@(s) find(strcmp(nm,s)), vv); id = dr.inv_order_var(idx);
    Vt = dlyap(A, B*Mx.Sigma_e*B'); sdT = sqrt(diag(Vt(id,id)))'*100./ss(idx)';
    share = zeros(numel(vv),numel(grp));
    for g=1:numel(grp)
      Sg = zeros(size(Mx.Sigma_e)); for s_=grp{g}{2}, j=find(strcmp(en,s_{1})); Sg(j,j)=Mx.Sigma_e(j,j); end
      Vg = dlyap(A, B*Sg*B'); share(:,g) = diag(Vg(id,id))./diag(Vt(id,id));
    end
    for k=1:numel(vv), fprintf(f,'%.2f,%g,%s,%.6f%s\n',w,ph,vv{k},sdT(k),sprintf(',%.4f',share(k,:))); end
  end
end
fclose(f);
disp('ok')
