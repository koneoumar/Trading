tic 

clear;

S0 = 100;
sigma = .2;
r = .1;
T = 1;
K = 95;

nbpaths = 30*10^6/100 ;  % il faut 30 M de tirages pour retrouver 16.44 et 9 secondes %

% pré-réservation d'espace mémoire (RAM) pour gain de temps de réponse notable %
S = zeros(1,nbpaths);
C = zeros(1,nbpaths);
% pré-calcul des tirages aléatoires pour un gain de temps modeste %
RN = randn(1,nbpaths);

rng(0);

for i = 1:nbpaths

    S(i) = S0 * exp ( (r - 1/2*sigma^2) * T + sigma * RN(i) * sqrt(T) ) ;
    C(i) = max( S(i) - K , 0 ) ;

end

C0 = exp(-r*T) * mean(C) ;

Erreur = exp(-r*T) * std(C) / sqrt(nbpaths) ;

interval = [ round(C0 - Erreur,2)  round(C0 + Erreur,2) ] ;  % au delà du centime la précision n'importe plus %

incertitude_cotation = round(C0 + Erreur,2) - round(C0 - Erreur,2) ; % il faut trouver 0 %

toc

figure;
hold on ;
[nboccur_S , bornes_S] = hist(S,100);
bar(bornes_S , nboccur_S, 'edgecolor', 'b', 'facecolor', 'b');
[nboccur_C , bornes_C] = hist(C,100);
bar(bornes_C , nboccur_C, 'edgecolor', 'g', 'facecolor', 'g');
title({ 'Aucune réduction de variance' ; 'En bleu histogramme du cours, en vert du payoff' ; ''} , 'FontWeight', 'bold' ) ;

rand

%{
j=0;
S0 = 100;
mu = 0.15 ;
sigma = 0.2 ;
T = 1 ;
%}


%{
S0 = 100;
sigma = .2;
r = .1;
T = 1;
K = 95;

nbpaths = 5.5*10^6 ;  % il faut 5.5 M de tirages pour retrouver 16.44 contre 30 M sans réduction de variance %

S=zeros(1,nbpaths);
payoff = zeros(1, nbpaths);

RN = randn(1, nbpaths);

for i=1:nbpaths
    S(i) = S0 * exp(())
end
%}
%epsilon = randn(1,_np_path)
%RN = randn(1, );
% fo
% C  =   S N(d1) –  K e-rT N(d2) 


%{
M = 10^6;
Nmin = 10^5;
Nmax = 50*M * 1 + M * 0; % 50M pour la moyenne, 1M pour l'écart type

% Nmin = Nmax; % pour tester un seul point

pas = 10^5; % Pas de 10^5 car inutile d'avoir tous les points
abscisses = Nmin:pas:Nmax;
nbpoints = size(abscisses,2);

Estimated_Mean_S = zeros(1,nbpoints);
Estimated_Std_S = zeros(1,nbpoints);
S = zeros(1,Nmax);

for N = Nmin:pas:Nmax
    j=j+1;
    for i = 1:N
        epsilon=randn;
        S(1,i) = S0 * exp((mu - (sigma^2)/2)*T + sigma*epsilon*sqrt(T));
    end
    Estimated_Mean_S(1, j) = mean( S(1, :) );
    Estimated_Std_S(1, j) = std( S(1, :) );
end

% Environ 50M de tirages sont nécessaires à la convergence de la moyenne sous le centime %
True_Mean_S = ones( 1 , size(abscisses,2) ) * S0 * exp(mu * T); % l'instruction yline de 2018 est plus directe
% Alors que 1M suffisent pour l'écart type
True_Std_S = ones( 1 , size(abscisses,2) ) * S0 * exp(mu * T) * sqrt(exp(sigma^2 * T)-1);  % l'instruction yline de 2018 est plus directe
%}

%{
load("CAC40quotes.mat");
[n_cours, n_stock]=size(CAC40quotes);

%u = zeros()
cac40_ui_daily = zeros(n_cours-1, n_stock);
cac40_ui_weekly = zeros((n_cours-1)/5, n_stock);
cac40_ui_monthly = zeros((n_cours-6)/30, n_stock);


%u_temp = log(CAC40quotes);

% daily
for i =1:n_stock
    for j =2:n_cours
        cac40_ui_daily(j-1, i) = log(CAC40quotes(j-1, i)) - log(CAC40quotes(j, i));
    end
end
s_daily = std(cac40_ui_daily);
s_star_daily_pa = s_daily/sqrt(1/256);


% weekly
for i =1:n_stock
    k=0;
    for j =6:5:n_cours
        k=k+1;
        cac40_ui_weekly(k, i) = log(CAC40quotes(j-5, i)) - log(CAC40quotes(j, i));
    end
end
s_weekly = std(cac40_ui_weekly);
s_star_weekly_pa = s_weekly/sqrt(1/256/5);

% monthly
for i =1:n_stock
    k=0;
    for j =6:30:n_cours
        k=k+1;
        cac40_ui_monthly(k, i) = log(CAC40quotes(j-5, i)) - log(CAC40quotes(j, i));
    end
end
s_monthly = std(cac40_ui_weekly);
s_star_monthly_pa = s_monthly/sqrt(1/256/30);

%}
%{
u_temp_reversed = flipud(u_temp);

u = u_temp_reversed(2:end,:) - u_temp_reversed(1:end-1,:);

S_daily = std(u);
u_mean = mean(u)
%}

%{
%N=10;

a=.05;
b=.08;
S_initial = 40;

ymin=0;
ymax =80;

% Δx = aΔt+bε*sqrt(Δt)

function [x, S] = geometric_brownian_f(delta_t, N, a, b, S_initial)
step=1;
epsilon= randn(1, N/delta_t);
S=zeros(1, N/delta_t);
%x=0:1:(N/delta_t-1);
x=0:delta_t:N-delta_t;

S(1) = S_initial;
for n=2:step:N/delta_t
    % Δx = aΔt+bε*sqrt(Δt)
    S(n) = S(n-1) + a*S(n-1)*delta_t + b*S(n-1)*epsilon(n)*sqrt(delta_t);
end

end

function create_plot(N, x, z, delta_t)
% create a plot of the Wiener
%figure;
plot(x, z);
%title("z(0"+","+ (N/delta_t-1)+") & delta_t="+delta_t);
end

% first Wiener Generalized
NA = 10;
delta_tA = 1;
[xA, zA] = geometric_brownian_f(delta_tA, NA, a, b, S_initial);

NB = 10;
delta_tB = 1/52;
[xB, zB] = geometric_brownian_f(delta_tB, NB, a, b, S_initial);

NC = 10;
delta_tC = 1/260;
[xC, zC] = geometric_brownian_f(delta_tC, NC, a, b, S_initial);

figure;

create_plot(NA, xA, zA, delta_tA);
hold on
create_plot(NB, xB, zB, delta_tB);
create_plot(NC, xC, zC, delta_tC);
hold off;

%yline([ymax ymin], '--', {'Up Threshold','Down Threshold'});
yline(ymin, '--r', 'Down Threshold');
yline(ymax, '--g', 'Up Threshold');

xlabel('x');
ylabel('z');
%legend('delta_t='+delta_tA,'delta_t='+delta_tB,'delta_t='+delta_tC)
legend(sprintf('delta_t=%.5f',delta_tA), sprintf('delta_t=%.5f',delta_tB), sprintf('delta_t=%.5f',delta_tC))
%legend('a'+num2str(delta_tA), 'b', 'c')

%}
