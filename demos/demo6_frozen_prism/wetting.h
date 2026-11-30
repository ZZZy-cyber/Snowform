// Angles through the liquid. Solid normals point from the solid into the fluid.
#pragma once
struct Wetting {
 static constexpr double sigma=.072, rho=998., gravity=9.81;
 double glass,ice;
 static double angle(const char *name,double degrees){
    if(const char *s=std::getenv(name))degrees=std::stod(s);
    if(!(degrees>0 && degrees<180))throw std::runtime_error("contact angle must be in (0,180)");
    return degrees*M_PI/180;
 }
 Wetting():glass(angle("PRISM_GLASS_ANGLE_DEG",20)),ice(angle("PRISM_ICE_ANGLE_DEG",12)){}
 static V tangent(V air,V solid){
    V t=air-solid*air.dot(solid);
    return t.norm()>1e-8?V(t.normalized()):V::Zero();
 }
 // Inward (colour-gradient) normal used in the curvature pressure jump.
 static V inward(V old,V solid,double theta){
    return -std::cos(theta)*solid+std::sin(theta)*tangent(old,solid);
 }
 // Unit surface co-normal directed away from the ice into the water-air sheet.
 static V traction(V air,V solid,double theta){
    return std::sin(theta)*solid-std::cos(theta)*tangent(air,solid);
 }
};
