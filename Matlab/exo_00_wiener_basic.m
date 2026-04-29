clear;

rng(0);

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
title("z(0"+","+ (N/delta_t-1)+") & delta_t="+delta_t + " & Nbre_year="+N);
