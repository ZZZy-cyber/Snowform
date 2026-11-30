V n;double s;Patch &patch=patches[2*i+plane];
      if(!planeContact(lo,hi,plane,x[i],r[i]+interface.release,n,s)){
          patch=Patch{};continue;
      }
      double dep=maximum(0.,r[i]-s);
      V lever=n*(-s),u=v[i]+cross(w[i],lever);double vn=dot(u,n);V t=u-n*vn;double vt=mag(t);
      double k=1.8*m[i]*1.e6/(220*h*h),c=2*gammaW*sqrt(k*m[i]);
      double fn=dep>0 ? maximum(0.,k*dep-c*vn):0.,ft=minimum(muW*fn,.23*m[i]*vt/dt);
      V f=n*fn-t*(ft/maximum(vt,1e-12));V moment=cross(lever,f);
      interface.apply(patch,plane,n,s-r[i],fn,r[i],m[i],v[i],w[i],dt,f,moment);
      force[i]+=f;torque[i]+=moment;
      visc+=maximum(0.,(k*dep-fn)*vn*dt);fric+=ft*vt*dt;contactE+=.5*k*dep*dep;
      if(!plane){wallX+=f.x*dt;wallY+=f.y*dt;wallZ+=f.z*dt;reaction+=fn;wContact+=fn*dt;penetration=maximum(penetration,dep);if(firstWall<0 && fn>0)firstWall=clock;}
      else{floorX+=f.x*dt;floorY+=f.y*dt;floorZ+=f.z*dt;}