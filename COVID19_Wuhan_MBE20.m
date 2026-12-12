function COVID_19()
day=19;
xdata=zeros(1,day);
for k=1:day
    xdata(k)=k;
end
Ydata=[495 572 618 698 1590 1905 2261 2635 3215 4109 5142 6384 8351 10117 11618];
ydata=[Ydata 13603 14982 16902 18454];

N=9000000;mu=0.011/365;Lambda=N*mu;alpha=1/7;w=0.01;sigma=1;
gamma=1/15;be0=3.11*10^(-8);bi0=0.62*10^(-8);xi2=0;
w1=w+gamma+mu; am=alpha+mu; 

I_0=ydata(1)-20; L=day; last=xdata(L);
Istart=1; Iend=last; step_siz=1;

x0(1)=2*10^(-8);  x0(2)=1.5; x0(3)=1.5; LB=[0 0 0];
E_0=1000; R_0=10; D_0=10;S_0=N-I_0-E_0-D_0-R_0; V_0=10000;
INITIAL=[S_0,E_0,I_0,R_0,V_0,D_0];
[x,~,residual,~,~,~,jacobian]=lsqcurvefit(@Model_f, x0, xdata, ydata, LB);
ci=nlparci(x,residual,'jacobian',jacobian,'alpha',0.05);
bv0=x(1);  xi1=x(2); c=x(3); 

fprintf('bv0=%f\nxi1=%f\nc=%f\n',bv0*10^8,xi1,c);
R1=be0*N/am;R2=alpha*bi0*N/w1/am;
R3=(w1*xi1+alpha*xi2)*bv0*N/sigma/w1/am;
R0=R1+R2+R3;fprintf('R1=%f\tR2=%f\tR3=%f\nR0=%f\n',R1,R2,R3,R0);

[t, Y] = ode23(@Model_nCoV, (Istart:step_siz:Iend), INITIAL);

g=(xdata-1)/step_siz+1;
y=zeros(1,L);
for n=1:L
    y(n)=Y(g(n),3)+Y(g(n),4)+Y(g(n),6);
end
nmse=immse(y,ydata)/mean(ydata)/mean(y);
fprintf('NMSE=%.5f\n',nmse);
Curve=Y(:,3)+Y(:,4)+Y(:,6);
figure(1)
h_l=plot(t, Curve,'r'); hold on;
set(h_l,'linewidth',1);
h_2=plot(xdata,ydata,'bo'); hold off;
set(h_2,'linewidth',1);
xlabel('Days')
ylabel('Cumulative Confirmed Cases')
axis([1 day 0 inf])

T=300; tspan=(1:step_siz:T);

[t, Y] = ode23(@Model_nCoV, tspan, INITIAL);
figure (2)
plot(t,Y(:,2),'b',t,Y(:,3),'r', 'linewidth',1.5);
xlabel('Days');ylabel('Cases')
legend('Exposed','Infected','location','best')
axis([1 T 0 inf])

    function dy=Model_nCoV(~,y)
        dy=zeros(6,1);
        dy(1) = Lambda-(be0*y(2)/(1+c*y(2)/10^4)+bi0*y(3)/(1+c*y(3)/10^4)...
            +bv0*y(5)/(1+c*y(5)/10^4)+mu)*y(1);
        dy(2) = (be0*y(2)/(1+c*y(2)/10^4)+bi0*y(3)/(1+c*y(3)/10^4)...
            +bv0*y(5)/(1+c*y(5)/10^4))*y(1)-(alpha+mu)*y(2);
        dy(3) = alpha*y(2)-(w+gamma+mu)*y(3);
        dy(4) = gamma*y(3)-mu*y(4);
        dy(5) = xi1*y(2)+xi2*y(3)-sigma*y(5);
        dy(6) = (w+mu)*y(3)+mu*y(4);
    end
    
    function f_curve=Model_f(x0,xdata)
        f_curve=zeros(1,L);   
        bv0=x0(1); xi1=x0(2); c=x0(3);
        [t, y] = ode23(@Model_nCoV, (Istart:step_siz:Iend), INITIAL);
        for i=1:L
            ind=find(xdata(i)==t);
            f_curve(i)=y(ind,3)+y(ind,4)+y(ind,6);
        end
    end
end