clear;

rng(0);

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
