@#ifndef MODO
  @#define MODO = "simul"
@#endif
@#ifndef BASE
  @#define BASE = "Base_FT4_sa.mat"
@#endif
@#ifndef MODA
  @#define MODA = "moda_r5_FT"
@#endif
@#ifndef PSB
  @#define PSB = "0.5"
@#endif
// PSB: desvio-padrão da priori de psi_LTV_B e psi_ups_B (sensibilidade: -DPSB="1.0")
@#ifndef LTVOBS
  @#define LTVOBS = 0
@#endif
// BASE: "Base_FT4_sa.mat" (completa) ou "Base_FT4_semcrise_sa.mat" (2008T3-2012T4 como faltantes).
//   Dívida = FYGFGDQ188S (em poder do público), variação dessazonalizada.
// MODA: "moda_r5_FT" (completa) ou "moda_r5_semcrise_FT" (sem crise).
// LTVOBS = 1: inclui o LTV médio dos financiamentos (FHFA/MIRS) como observável (precisa da coluna ltv_obs na base)
// MODO: "simul" (IRFs), "ident" (identificação de Iskrev), "estim" (estimação bayesiana)

/*
 Governança macroprudencial e choques fiscais -- versão com canal de títulos (9/dez/2026)
 Regra: (1-om)*psi*hiato + om*(psi_B -/+ phiB/10)*dívida, om = omega*(1-statute); R_B = R + phiB/400*aperto.
 Com phiB = 0 e psi_B = (1-omega)/omega * psi_B(estimado) reproduz exatamente o modelo estimado.
 Origem: FT_DSGE.mod
 Costa-Junior, Garcia-Cintado e Teixeira

 Estrutura (no espírito de Gerali et al. 2010 / Garcia Revelo e Levieuge 2022), em forma NÃO LINEAR,
 com estado estacionário analítico (steady_state_model) e fechamento contábil verificado:
   - famílias pacientes (poupam em depósitos, possuem capital, firmas e habitação);
   - famílias impacientes (tomam crédito imobiliário sob restrição de colateral com LTV);
   - habitação em oferta fixa (h_P + h_I = 1);
   - firmas com preços à la Rotemberg; produtores de capital com custo de ajuste do investimento;
   - bancos: taxa de depósito com markdown sobre a taxa básica, taxa de atacado = básica menos o termo
     de alavancagem (requerimento de capital upsilon), markup no varejo; os bancos carregam a dívida
     pública (peso de risco zero) -> elo bancos-soberano (Reis 2021);
   - governo: G, alíquota sobre o trabalho e tributo lump-sum, todos com regra de dívida;
   - política monetária: regra de Taylor;
   - política macroprudencial: LTV e requerimento de capital reagem ao hiato de crédito e,
     nas regras "debt-aware", à dívida pública/PIB;
   - governança: omega = peso do Tesouro na decisão macroprudencial. Sob discrição (statute = 0) a
     reação das regras é atenuada por (1 - omega), como m* = (1-omega)chi g / D(omega) no WP;
     com a regra fixada em lei (statute = 1) omega deixa de importar.

 A restrição orçamentária dos pacientes é omitida (Lei de Walras); o arquivo checa_walras.m confere
 que ela vale nas IRFs.
*/

var c_P c_I l_P l_I h_P h_I lam_P lam_I mu_I d b_I q_h
    I K q_k r_k Y L w mc pi
    Kb B R R_d R_wb R_I upsilon LTV j_b
    G tau_l T
    by cy
    A z_i S_h S_P S_mk sm sG stau sT sLTV sups
    dy_obs dc_obs pi_obs r_obs cyg_obs qhg_obs dby_obs dG_obs
@#if LTVOBS
    ltv_obs
@#endif
    ;

var R_B;   // taxa dos títulos públicos (com prêmio de conveniência ligado à regulação)
varexo e_A e_i e_h e_P e_mk e_m e_G e_tau e_T e_LTV e_ups;

parameters beta_P beta_I a_hab phi_l alpha delta kappa_i kappa_p eps_y
           eps_d eps_I kappa_Kb l_bar theta_T hI_tgt
           gy_ss by_ss cy_ss tau_ss LTV_ss ups_ss
           rho_R phi_pi phi_y
           gam_G phi_G gam_tau phi_tau gam_T phi_T
           rho_LTV psi_LTV psi_LTV_B rho_ups psi_ups psi_ups_B
           omega statute phiB
           rho_A rho_i rho_h rho_P rho_mk rho_m rho_G rho_tau rho_T rho_LTVs rho_upss;

// ---------------- Calibração (trimestral) ----------------
beta_P  = 0.9943;    // Gerali et al.
beta_I  = 0.975;
a_hab   = 0.856;     // hábito externo (Gerali et al.)
phi_l   = 1;         // inverso da elasticidade de Frisch
alpha   = 0.33;
delta   = 0.025;
kappa_i = 10.18;     // custo de ajuste do investimento (Gerali et al.)
kappa_p = 28.65;     // custo de ajuste de preços (Gerali et al.)
eps_y   = 6;         // markup de bens 1.2
eps_d   = -1.46;     // markdown dos depósitos 0.593 (Gerali et al.)
eps_I   = 2.79;      // markup sobre a taxa de atacado (líquida) 1.56 (Gerali et al.)
kappa_Kb= 11.07;     // custo de desviar do requerimento de capital (Gerali et al.)
l_bar   = 1/3;       // horas de cada tipo de família
theta_T = 0.6;       // parcela do tributo lump-sum paga pelos pacientes
hI_tgt  = 0.5;       // parcela do estoque de habitação dos impacientes (riqueza imobiliária ~2,9 PIB anual)

gy_ss   = 0.20;      // G/Y
by_ss   = 3.0;       // dívida/PIB trimestral (= 75% do PIB anual)
cy_ss   = 2.2;       // crédito imobiliário/PIB trimestral (= 55% do PIB anual)
tau_ss  = 0.25;      // alíquota sobre o trabalho
LTV_ss  = 0.75;
ups_ss  = 0.10;      // requerimento de capital (capital/empréstimos)

rho_R   = 0.80;  phi_pi = 1.8;  phi_y = 0.10;

gam_G   = 0.75;  phi_G   = -0.10;   // G reage à dívida/PIB defasada (em log)
gam_tau = 0.75;  phi_tau = 0.10;    // alíquota (pontos) por 1 log-ponto de dívida/PIB
gam_T   = 0.75;  phi_T   = 0.10;    // tributo lump-sum (fração de Y) por 1 log-ponto de dívida/PIB

// Regras macroprudenciais (baseline: debt-blind, discrição sem Tesouro)
rho_LTV = 0.90;  psi_LTV = -1.0;  psi_LTV_B = 0;
rho_ups = 0.90;  psi_ups =  1.0;  psi_ups_B = 0;
omega   = 0;     // peso do Tesouro na decisão macroprudencial (0 a 1)
statute = 0;     // 1 = regra fixada em lei (imune a omega)
phiB    = 0;     // canal de títulos (eta): pp anuais de rendimento por log-ponto de aperto; 0 = sem canal
@#if MODO != "simul"
phi_T   = 0;     // estimação: lump-sum não reage à dívida (moda na fronteira)
omega   = 0.75;  // EUA: omega_mp = (A+B)/2 = (0,5+1)/2 (codificação verificada)
@#endif

rho_A = 0.90; rho_i = 0.50; rho_h = 0.90; rho_P = 0.50; rho_mk = 0.80; rho_m = 0.0;
rho_G = 0; rho_tau = 0; rho_T = 0; rho_LTVs = 0; rho_upss = 0;   // choques de política iid: a persistência vem das regras (gam, rho_LTV, rho_ups)

model;
// ---- parâmetros derivados do estado estacionário ----
#Rd_ss  = 1/beta_P;
#R_ss   = 1 + (Rd_ss-1)*(eps_d-1)/eps_d;
#RI_ss  = 1 + eps_I/(eps_I-1)*(R_ss-1);
#mc_ss  = (eps_y-1)/eps_y;
#rk_ss  = 1/beta_P - 1 + delta;
#L_ss   = 2*l_bar;
#K_ss   = (alpha*mc_ss/rk_ss)^(1/(1-alpha))*L_ss;
#Y_ss   = K_ss^alpha*L_ss^(1-alpha);
#I_ss   = delta*K_ss;
#w_ss   = (1-alpha)*mc_ss*Y_ss/L_ss;
#G_ss   = gy_ss*Y_ss;
#B_ss   = by_ss*Y_ss;
#T_ss   = G_ss + (R_ss-1)*B_ss - tau_ss*w_ss*L_ss;
#bI_ss  = cy_ss*Y_ss;
#Kb_ss  = ups_ss*bI_ss;
#d_ss   = bI_ss + B_ss - Kb_ss;
#jb_ss  = (RI_ss-1)*bI_ss + (R_ss-1)*B_ss - (Rd_ss-1)*d_ss;
#delta_b = jb_ss/Kb_ss;
#cI_ss  = (1-tau_ss)*w_ss*l_bar - (1-theta_T)*T_ss - (RI_ss-1)*bI_ss;
#cP_ss  = Y_ss - cI_ss - I_ss - G_ss - delta_b*Kb_ss;
#lamP_ss = 1/cP_ss;
#lamI_ss = 1/cI_ss;
#mu_ss  = lamI_ss*(1-beta_I*RI_ss)/RI_ss;
#hI_ss  = hI_tgt;
#qh_ss  = RI_ss*bI_ss/(LTV_ss*hI_ss);
#j_P    = (1-hI_ss)*lamP_ss*qh_ss*(1-beta_P);                    // peso da habitação, pacientes
#j_I    = hI_ss*qh_ss*(lamI_ss*(1-beta_I) - mu_ss*LTV_ss);         // peso da habitação, impacientes
#chi_P  = lamP_ss*(1-tau_ss)*w_ss/l_bar^phi_l;
#chi_I  = lamI_ss*(1-tau_ss)*w_ss/l_bar^phi_l;
#om     = omega*(1-statute);   // peso efetivo do Tesouro
#x      = z_i*I/I(-1);
#x1     = z_i(+1)*I(+1)/I;

// ---- famílias pacientes ----
[name='lam_P']   lam_P = S_P*(1-a_hab)/(c_P - a_hab*c_P(-1));
[name='l_P']     chi_P*l_P^phi_l = lam_P*(1-tau_l)*w;
[name='h_P']     j_P*S_h/h_P = lam_P*q_h - beta_P*lam_P(+1)*q_h(+1);
[name='Euler P'] lam_P = beta_P*lam_P(+1)*R_d/pi(+1);

// ---- famílias impacientes ----
[name='lam_I']   lam_I = S_P*(1-a_hab)/(c_I - a_hab*c_I(-1));
[name='l_I']     chi_I*l_I^phi_l = lam_I*(1-tau_l)*w;
[name='orc I']   c_I + q_h*(h_I - h_I(-1)) + R_I(-1)*b_I(-1)/pi = (1-tau_l)*w*l_I + b_I - (1-theta_T)*T;
[name='colat']   R_I*b_I = LTV*q_h(+1)*h_I*pi(+1);
[name='b_I']     lam_I - mu_I*R_I = beta_I*lam_I(+1)*R_I/pi(+1);
[name='h_I']     j_I*S_h/h_I = lam_I*q_h - beta_I*lam_I(+1)*q_h(+1) - mu_I*LTV*q_h(+1)*pi(+1);
[name='habit']   h_P + h_I = 1;

// ---- capital ----
[name='q_k']     1 = q_k*(1 - kappa_i/2*(x-1)^2 - kappa_i*(x-1)*x)
                     + beta_P*lam_P(+1)/lam_P*q_k(+1)*kappa_i*(x1-1)*x1*I(+1)/I;
[name='K']       K = (1-delta)*K(-1) + (1 - kappa_i/2*(x-1)^2)*I;
[name='Euler K'] q_k = beta_P*lam_P(+1)/lam_P*(r_k(+1) + (1-delta)*q_k(+1));

// ---- firmas ----
[name='Y']       Y = A*K(-1)^alpha*L^(1-alpha);
[name='w']       w = (1-alpha)*mc*Y/L;
[name='r_k']     r_k = alpha*mc*Y/K(-1);
[name='Phillips'] (1-eps_y) + eps_y*mc - kappa_p*(pi-1)*pi
                  + beta_P*lam_P(+1)/lam_P*kappa_p*(pi(+1)-1)*pi(+1)*Y(+1)/Y = 0;
[name='L']       L = l_P + l_I;

// ---- bancos ----
[name='balanço'] b_I + B = d + Kb;
[name='lucro']   j_b = (R_I(-1)-1)*b_I(-1) + (R_B(-1)-1)*B(-1) - (R_d(-1)-1)*d(-1);
[name='Kb']      Kb = ((1-delta_b)*Kb(-1) + j_b)/pi - kappa_Kb/2*(Kb/b_I - upsilon)^2*Kb;
[name='atacado'] R_wb = R - kappa_Kb*(Kb/b_I - upsilon)*(Kb/b_I)^2;
[name='R_I']     R_I = 1 + eps_I/(eps_I-1)*S_mk*(R_wb-1);   // S_mk: choque de oferta de crédito (markup)
[name='R_d']     R_d = 1 + eps_d/(eps_d-1)*(R-1);

// ---- governo ----
[name='orc G']   B = R_B(-1)*B(-1)/pi + G - tau_l*w*L - T;
[name='R_B']     R_B = R + phiB/400*(log(LTV/LTV_ss) - log(upsilon/ups_ss));   // aperto (LTV menor, upsilon maior) barateia a dívida
[name='G']       log(G/G_ss) = gam_G*log(G(-1)/G_ss) + (1-gam_G)*phi_G*log(by(-1)/by_ss) + sG;
[name='tau']     tau_l - tau_ss = gam_tau*(tau_l(-1)-tau_ss) + (1-gam_tau)*phi_tau*log(by(-1)/by_ss) + stau;
[name='T']       T - T_ss = gam_T*(T(-1)-T_ss) + (1-gam_T)*phi_T*Y_ss*log(by(-1)/by_ss) + Y_ss*sT;

// ---- política monetária e macroprudencial ----
[name='Taylor']  log(R/R_ss) = rho_R*log(R(-1)/R_ss) + (1-rho_R)*(phi_pi*log(pi) + phi_y*log(Y/Y_ss)) + sm;
[name='LTV']     log(LTV/LTV_ss) = rho_LTV*log(LTV(-1)/LTV_ss)
                   + (1-rho_LTV)*((1-om)*psi_LTV*log(cy/cy_ss) + om*(psi_LTV_B - phiB/10)*log(by/by_ss)) + sLTV;
[name='ups']     log(upsilon/ups_ss) = rho_ups*log(upsilon(-1)/ups_ss)
                   + (1-rho_ups)*((1-om)*psi_ups*log(cy/cy_ss) + om*(psi_ups_B + phiB/10)*log(by/by_ss)) + sups;

// ---- restrição de recursos ----
[name='recursos'] Y = c_P + c_I + I + G + delta_b*Kb(-1)/pi + kappa_Kb/2*(Kb/b_I - upsilon)^2*Kb
                      + kappa_p/2*(pi-1)^2*Y;

// ---- razões ----
by = B/Y;
cy = b_I/Y;

// ---- choques ----
log(A)   = rho_A*log(A(-1)) + e_A;
log(z_i) = rho_i*log(z_i(-1)) + e_i;
log(S_h) = rho_h*log(S_h(-1)) + e_h;
log(S_P) = rho_P*log(S_P(-1)) + e_P;
log(S_mk) = rho_mk*log(S_mk(-1)) + e_mk;
sm   = rho_m*sm(-1) + e_m;
sG   = rho_G*sG(-1) + e_G;
stau = rho_tau*stau(-1) + e_tau;
sT   = rho_T*sT(-1) + e_T;
sLTV = rho_LTVs*sLTV(-1) + e_LTV;
sups = rho_upss*sups(-1) + e_ups;

// ---- equações de observação ----
// taxas: log-diferenças trimestrais sem média; hiatos: HP unilateral (lambda = 400.000), como o hiato de Basileia
dy_obs  = log(Y/Y(-1));
dc_obs  = log((c_P+c_I)/(c_P(-1)+c_I(-1)));
pi_obs  = log(pi);
r_obs   = log(R/R_ss);
cyg_obs = log(cy/cy_ss);            // hiato crédito imobiliário/PIB
qhg_obs = log(q_h/qh_ss);           // hiato do preço real de imóveis
dby_obs = (by - by(-1))/4;          // variação da dívida/PIB ANUAL (fração do PIB anual)
dG_obs  = log(G/G(-1));
@#if LTVOBS
ltv_obs = log(LTV/LTV_ss);           // LTV médio dos financiamentos novos (log, sem média)
@#endif
end;

steady_state_model;
R_d   = 1/beta_P;
R     = 1 + (R_d-1)*(eps_d-1)/eps_d;
R_wb  = R;
R_B   = R;
R_I   = 1 + eps_I/(eps_I-1)*(R-1);
mc    = (eps_y-1)/eps_y;
r_k   = 1/beta_P - 1 + delta;
q_k   = 1;
pi    = 1;
l_P   = l_bar;  l_I = l_bar;  L = 2*l_bar;
K     = (alpha*mc/r_k)^(1/(1-alpha))*L;
Y     = K^alpha*L^(1-alpha);
I     = delta*K;
w     = (1-alpha)*mc*Y/L;
G     = gy_ss*Y;
B     = by_ss*Y;
tau_l = tau_ss;
T     = G + (R-1)*B - tau_l*w*L;
b_I   = cy_ss*Y;
upsilon = ups_ss;
Kb    = upsilon*b_I;
d     = b_I + B - Kb;
j_b   = (R_I-1)*b_I + (R-1)*B - (R_d-1)*d;
c_I   = (1-tau_l)*w*l_I - (1-theta_T)*T - (R_I-1)*b_I;
c_P   = Y - c_I - I - G - (j_b/Kb)*Kb;
lam_P = 1/c_P;
lam_I = 1/c_I;
mu_I  = lam_I*(1-beta_I*R_I)/R_I;
LTV   = LTV_ss;
h_I   = hI_tgt;
h_P   = 1 - h_I;
q_h   = R_I*b_I/(LTV*h_I);
by    = B/Y;
cy    = b_I/Y;
A = 1; z_i = 1; S_h = 1; S_P = 1; S_mk = 1;
sm = 0; sG = 0; stau = 0; sT = 0; sLTV = 0; sups = 0;
dy_obs = 0; dc_obs = 0; pi_obs = 0; r_obs = 0; cyg_obs = 0; qhg_obs = 0; dby_obs = 0; dG_obs = 0;
@#if LTVOBS
ltv_obs = 0;
@#endif

end;

steady;
check;

shocks;
var e_A;   stderr 0.01;
var e_i;   stderr 0.01;
var e_h;   stderr 0.01;
var e_P;   stderr 0.01;
var e_mk;  stderr 0.05;
var e_m;   stderr 0.0025;
var e_G;   stderr 0.01;
var e_tau; stderr 0.005;
var e_T;   stderr 0.005;
var e_LTV; stderr 0.01;
var e_ups; stderr 0.01;
end;

@#if MODO == "simul"
stoch_simul(order=1, irf=20, nograph, nomoments, nocorr, noprint);
@#else
varobs dy_obs dc_obs pi_obs r_obs cyg_obs qhg_obs dby_obs dG_obs
@#if LTVOBS
  ltv_obs
@#endif
  ;

// omega fixado pelo índice de governança: EUA, omega_mp = 0,75 (A = 0,5; B = 1)
// sob discrição, a reação efetiva é (1-omega)*psi; omega e psi não são identificados separadamente.
// phi_T calibrado em 0,1 na simulação; na estimação a moda foi a 0 (fronteira) -> fixado: gam_T/phi_T ver LEIAME.
// kappa_Kb calibrado (colinear com psi_ups); persistência dos choques de política fixada em 0 (colinear com gam/rho das regras).
estimated_params;
rho_R,     beta_pdf,      0.75, 0.10;
phi_pi,    gamma_pdf,     1.80, 0.25;
phi_y,     gamma_pdf,     0.125, 0.05;
a_hab,     beta_pdf,      0.70, 0.10;
kappa_i,   gamma_pdf,     5.0,  2.0;
kappa_p,   gamma_pdf,     30.0, 10.0;
gam_G,     , 0.01, 0.995, beta_pdf, 0.70, 0.10;
phi_G,     , -1.0, -0.01, normal_pdf, -0.20, 0.10;   // truncada: gasto cai quando a dívida sobe
gam_tau,   , 0.01, 0.995, beta_pdf, 0.70, 0.10;
phi_tau,   , 0.0, 1.0, normal_pdf, 0.10, 0.10;       // truncada: alíquota não cai com a dívida
gam_T,     , 0.01, 0.995, beta_pdf, 0.70, 0.10;
rho_LTV,   , 0.01, 0.97, beta_pdf, 0.80, 0.10;
psi_LTV,   normal_pdf,   -1.0,  1.0;
psi_LTV_B, normal_pdf,    0.0,  @{PSB};
rho_ups,   , 0.01, 0.97, beta_pdf, 0.80, 0.10;
psi_ups,   normal_pdf,    1.0,  1.0;
psi_ups_B, normal_pdf,    0.0,  @{PSB};
rho_A,     beta_pdf,      0.80, 0.10;
rho_i,     beta_pdf,      0.50, 0.20;
rho_h,     beta_pdf,      0.80, 0.10;   // persistência do choque de habitação
rho_P,     beta_pdf,      0.50, 0.20;
rho_mk,    beta_pdf,      0.80, 0.10;
stderr e_A,   inv_gamma_pdf, 0.01, inf;
stderr e_i,   inv_gamma_pdf, 0.01, inf;
stderr e_h,   inv_gamma_pdf, 0.01, inf;
stderr e_P,   inv_gamma_pdf, 0.01, inf;
stderr e_mk,  inv_gamma_pdf, 0.05, inf;
stderr e_m,   inv_gamma_pdf, 0.0025, inf;
stderr e_G,   inv_gamma_pdf, 0.01, inf;
stderr e_tau, inv_gamma_pdf, 0.005, inf;
stderr e_T,   inv_gamma_pdf, 0.005, inf;
stderr e_LTV, inv_gamma_pdf, 0.01, inf;
stderr e_ups, inv_gamma_pdf, 0.01, inf;
// erros de medida: priori inversa-gama (evita a fronteira em zero); média ~ 10-20% do dp dos dados
stderr dby_obs,  inv_gamma_pdf, 0.003, inf;
stderr cyg_obs,  inv_gamma_pdf, 0.01, inf;
stderr qhg_obs,  inv_gamma_pdf, 0.01, inf;
@#if LTVOBS
stderr ltv_obs,  inv_gamma_pdf, 0.005, inf;
@#endif
end;

  @#if MODO == "ident"
identification(advanced=1, max_dim_cova_group=1);
  @#else
// datafile: séries trimestrais transformadas como nas equações de observação (ver LEIAME)
// Metropolis partindo da moda salva (MODA). Teste antes mh_replic=5000, mh_nblocks=1 para calibrar mh_jscale (alvo 20-40%).
estimation(datafile='@{BASE}', first_obs=1, mode_file=@{MODA}, mode_compute=0, mode_check,
           mh_replic=250000, mh_nblocks=2, mh_drop=0.3, mh_jscale=0.25,
           bayesian_irf, irf=20, smoother) Y cy by LTV upsilon q_h;
  @#endif
@#endif
