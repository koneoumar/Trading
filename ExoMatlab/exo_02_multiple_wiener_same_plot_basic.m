clear;

rng(0);

%N=10;
ymin = -5;
ymax = +5;

function [x, z] = wiener_f(delta_t, N)
step=1;
epsilon= randn(1, N/delta_t);
z=zeros(1, N/delta_t);
%x=0:1:(N/delta_t-1);
x=0:delta_t:N-delta_t;

for n=2:step:N/delta_t
    %z(i) = z(i-1) + epsilon*sqrt(delta_t)
    z(n) = z(n-1) + epsilon(n)*sqrt(delta_t);
end

end

function create_plot(N, x, z, delta_t)
% create a plot of the Wiener
%figure;
plot(x, z);
%title("z(0"+","+ (N/delta_t-1)+") & delta_t="+delta_t);
end


% first Wiener
NA = 10;
delta_tA = 1;
[xA, zA]=wiener_f(delta_tA, NA);

% second Wiener
NB = 10;
delta_tB = 1/52;
[xB, zB]=wiener_f(delta_tB, NB);

% third Wiener
NC = 10;
delta_tC = 1/260;
[xC, zC]=wiener_f(delta_tC, NC);

figure;

create_plot(NA, xA, zA, delta_tA);
hold on
create_plot(NB, xB, zB, delta_tB);
create_plot(NC, xC, zC, delta_tC);
hold off;

yline(ymin, '--r', 'Down Threshold');
yline(ymax, '--g', 'Up Threshold');



xlabel('x');
ylabel('z');
%legend('delta_t='+delta_tA,'delta_t='+delta_tB,'delta_t='+delta_tC)
legend(sprintf('delta_t=%.5f',delta_tA), sprintf('delta_t=%.5f',delta_tB), sprintf('delta_t=%.5f',delta_tC))
%legend('a'+num2str(delta_tA), 'b', 'c')

%{
N=10;
step=1;
delta_t = 1/252;

epsilon= randn(1, N/delta_t);
%delta_t = 1/N;
z=zeros(1, N/delta_t);
x= 0:(N/delta_t-1);

for n=2:step:N/delta_t
    %z(i) = z(i-1) + epsilon*sqrt(delta_t)
    z(n) = z(n-1) + epsilon(n)*sqrt(delta_t);
end

figure;
plot(x, z);
title("z(0"+","+ (N/delta_t-1)+") & delta_t="+delta_t);

%}
%{
S0=1;
mu=0.095;
sigma=0.3;
T=1;
N=2*10^7;
step=10^5;

for n=1:step:N
    Z=randn(1, n); %epsilon
    ST=S0*exp((mu-(sigma^2)/2)+sigma*T*Z);
    M(floor(n/step)+1) = mean(ST);
end

z=zeros(1, N/delta_t);
hold on;

figure;
plot(x,z);
title("z(1"+","+ N/delta_t+") & delta_t="+delta_t);
end
%}