#pragma once
#include <Eigen/Geometry>
#include <vector>
#include <algorithm>
#include <cmath>

// Free six-degree-of-freedom box. Grid and box receive opposite impulses.
// state = centre, velocity, quaternion(wxyz), angular velocity, snow impulse xyz.
struct DropCube {
    using V=Eigen::Vector3d;
    struct Pair { std::size_t node; V arm,normal; double limit; };
    V x,v,omega,snow_impulse;
    Eigen::Quaterniond q;
    double half,mass,mu,inv_inertia;
    bool guided_x=false;
    explicit DropCube(const double* a,const double* spec) : x(a),v(a+3),omega(a+10),snow_impulse(a+13),
        q(a[6],a[7],a[8],a[9]),half(spec[0]/2),mass(spec[1]),mu(spec[2]),inv_inertia(1.5/(mass*half*half)) {}
    void store(double* a) const {
        Eigen::Map<V>{a}=x;Eigen::Map<V>{a+3}=v;
        a[6]=q.w();a[7]=q.x();a[8]=q.y();a[9]=q.z();Eigen::Map<V>{a+10}=omega;Eigen::Map<V>{a+13}=snow_impulse;
    }
    double effective(const V& arm,const V& dir,double inverse_node_mass) const {
        if(guided_x)return inverse_node_mass+dir.x()*dir.x()/mass;
        return inverse_node_mass+1./mass+inv_inertia*arm.cross(dir).squaredNorm();
    }
    void react(const V& arm,const V& impulse) {
        if(guided_x)v.x()-=impulse.x()/mass;
        else{v-=impulse/mass;omega-=inv_inertia*arm.cross(impulse);}
        snow_impulse-=impulse;
    }
    // Residual particle-level non-penetration after grid-to-particle transfer.
    // Moving the sample to the closest face does not add separating kinetic energy.
    void exclude(V& position,V& velocity,double particle_mass) {
        if((position-x).squaredNorm()>3*half*half)return;
        const V local=q.conjugate()*(position-x);
        Eigen::Index k;double depth=half-local.cwiseAbs().maxCoeff(&k);
        if(depth<=0)return;
        V axis=V::Zero();axis[k]=local[k]>=0?1.:-1.;
        const V normal=q*axis;
        position+=(depth+1.e-8)*normal;
        const V arm=position-x,relative=velocity-v-omega.cross(arm);
        const double closing=-relative.dot(normal);
        if(closing<=0)return;
        double j=closing/effective(arm,normal,1./particle_mass);
        V impulse=j*normal,tangent=relative+closing*normal;
        double speed=tangent.norm();
        if(speed>1.e-12) {
            tangent/=speed;
            impulse-=tangent*std::min(mu*j,speed/effective(arm,tangent,1./particle_mass));
        }
        velocity+=impulse/particle_mass;react(arm,impulse);
    }
    template<typename Nodes,typename Grid>
    void advance(Nodes& nodes,const std::vector<std::size_t>& active,const Grid& grid,double dt,double g,double contact_skin_cells=.6) {
        if(!guided_x)v.z()-=g*dt;
        const Eigen::Matrix3d rotation=q.toRotationMatrix();
        std::vector<Pair> contacts;
        for(auto id:active) {
            const auto& n=nodes[id];
            if(n.mass<1.e-12) continue;
            const auto col=id/grid.shape.z();
            V position=grid.origin+grid.dx*V(col/grid.shape.y(),col%grid.shape.y(),id%grid.shape.z());
            V arm=position-x,local=rotation.transpose()*arm;
            V dist=local.cwiseAbs().array()-half,excess=dist.cwiseMax(0.);
            const double gap=excess.norm()+std::min(dist.maxCoeff(),0.);
            // Swept contact uses the signed box distance. The legacy test adds a grid skin.
            if(gap>grid.dx*contact_skin_cells+dt*(v.norm()+omega.norm()*2*half+n.velocity.norm()))continue;
            V normal=V::Zero();
            if(excess.squaredNorm()>1e-16)normal=(excess.array()*local.array().sign()).matrix().normalized();
            else {Eigen::Index k;dist.maxCoeff(&k);normal[k]=local[k]>=0?1.:-1.;}
            normal=rotation*normal;
            contacts.push_back({id,arm-gap*normal,normal,-std::max(0.,gap-grid.dx*contact_skin_cells)/dt});
        }
        for(int sweep=0;sweep<4;++sweep) {
            for(std::size_t k=0;k<contacts.size();++k) {
                auto& c=contacts[sweep%2?contacts.size()-1-k:k];auto& n=nodes[c.node];
                V relative=n.velocity-v-omega.cross(c.arm);
                double vn=relative.dot(c.normal);
                if(vn>=c.limit)continue;
                double j=(c.limit-vn)/effective(c.arm,c.normal,1/n.mass);
                V impulse=j*c.normal;
                V tangent=relative-vn*c.normal;
                double speed=tangent.norm();
                if(speed>1e-10) {
                    tangent/=speed;
                    impulse-=std::min(mu*j,speed/effective(c.arm,tangent,1/n.mass))*tangent;
                }
                n.velocity+=impulse/n.mass;react(c.arm,impulse);
            }
            if(guided_x)continue;
            // The test uses a horizontal bed at z=0.
            for(int a:{-1,1}) for(int b:{-1,1}) for(int c:{-1,1}) {
                V arm=rotation*(half*V(a,b,c));const double gap=x.z()+arm.z();
                double vn=(v+omega.cross(arm)).z(),limit=-std::max(0.,gap)/dt;
                if(vn<limit) {
                    V impulse=V::UnitZ()*((limit-vn)/effective(arm,V::UnitZ(),0.));
                    v+=impulse/mass;omega+=inv_inertia*arm.cross(impulse);
                }
            }
        }
        x+=v*dt;double speed=omega.norm();
        if(speed>1e-12)q=(Eigen::Quaterniond(Eigen::AngleAxisd(speed*dt,omega/speed))*q).normalized();
    }
};
