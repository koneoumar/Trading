df[clear;

NA=21;
delta_tA=1/2;

NB=261;
delta_tB=1/52;

z=zeros(1, NA);
for i=2:NA
    z(i) = z(i-1) + delta_tA *randn;
end

figure;
plot(0:(NA-1),z);


z=zeros(1, NB);
for i=2:NB
    z(i) = z(i-1) + sqrt(delta_tB) *randn;
end

figure;
plot(0:(NB-1),z)