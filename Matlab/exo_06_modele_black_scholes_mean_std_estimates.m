clear;

rng(0);

j=0;
S0 = 100;
mu = 0.15 ;
sigma = 0.2 ;
T = 1 ;

%M = 10^6;
M = 10^6;
Nmin = 10^5;
%Nmax = 50*M * 1 + M * 0; % 50M pour la moyenne, 1M pour l'écart type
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
