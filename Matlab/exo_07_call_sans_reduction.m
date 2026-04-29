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
