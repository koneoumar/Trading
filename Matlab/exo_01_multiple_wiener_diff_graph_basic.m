clear;

rng(0);

%N=10;


function [x, z] = wiener_f(delta_t, N)
step=1;
epsilon= randn(1, N/delta_t);
z=zeros(1, N/delta_t);
x=0:1:(N/delta_t-1);

for n=2:step:N/delta_t
    %z(i) = z(i-1) + epsilon*sqrt(delta_t)
    z(n) = z(n-1) + epsilon(n)*sqrt(delta_t);
end

end

function create_plot(N, x, z, delta_t)
% create a plot of the Wiener
figure;
plot(x, z);
title("z(0"+","+ (N/delta_t-1)+") & delta_t="+delta_t);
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


create_plot(NA, xA, zA, delta_tA);
hold on
create_plot(NB, xB, zB, delta_tB);
create_plot(NC, xC, zC, delta_tC);
hold off;
