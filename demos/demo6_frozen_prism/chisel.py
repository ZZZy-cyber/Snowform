"""Three local flake scars made by a small ice chisel, joined to the main spall.
In each scar a broad inclined floor meets a steep flake lip and a feathered termination.
Control lengths are millimetres in the unskewed specimen reference."""
import numpy as np
# face (0=top,1=front), centre q, direction in that face, two half-widths, depth.
BLOWS=np.array([[0,20.8,-20.2,.88,-.475,4.25,2.55,.77],
                [0,18.0,-22.95,.967,-.255,3.10,1.95,.52],
                [1,20.4,21.85,.81,.586,3.80,2.30,.68]])
def distance(raw):
    raw=np.asarray(raw);x,y,z=raw[...,0],raw[...,1],raw[...,2]
    out=np.full_like(x,-1.)
    for face,cx,cy,ax,ay,length,width,depth in BLOWS:
        qy=y if face==0 else z
        dx=1000*x-cx;dy=1000*qy-cy
        u=(ax*dx+ay*dy)/length;v=(-ay*dx+ax*dy)/width
        if face==0:height=z;px,py,pz=x,y,.025
        else:height=-y;px,py,pz=x,-.025,z
        relief=.00016*np.sin(145*px+64*py+92*pz)*np.cos(82*px-117*py+69*pz)
        # Oblique crystalline flake floor and asymmetric, curved sidewalls.
        floor=.89+.40*u-.15*v-.17*np.abs(v+.31*u-.16)+.065*u*u
        floor+=.028*np.sin(10*u+1.8*v)*np.exp(-2*(u+.30)**2)
        edge=1-.52*u*u-v*v-.20*u*v+.13*u
        shape=np.minimum.reduce([floor,3.4*(1+u-.14*v),4.6*edge,4.2*(1.12-u+.10*v)])
        d=height-.025-relief+depth*.001*shape
        out=np.maximum(out,np.where(shape>0,d,-1.))
    return out
def carve(v,f,shear,pitch=.00016):
    from scratches import refine
    raw=v@np.linalg.inv(shear).T
    # Local bounds in original coordinates include the broad floor, curved rim and cut face.
    boxes=[(np.array([.012,-.0258,.0228]),np.array([.026,-.015,.026])),
           (np.array([.015,-.0258,.016]),np.array([.0258,-.0225,.026]))]
    def trim(vertices):
        result=vertices.copy();active=distance(vertices)>1e-10
        p=vertices[active];lo=np.zeros(len(p));hi=np.full(len(p),.12)
        for _ in range(20):
            mid=(lo+hi)/2
            outside=distance(p*(1-mid[:,None]))>0
            lo=np.where(outside,mid,lo);hi=np.where(outside,hi,mid)
        result[active]=p*(1-hi[:,None]);return result
    verts,faces,*_=refine(raw,f,np.zeros(len(f),'i1'),np.zeros(len(f),'i1'),np.zeros(3),pitch,boxes,trim)
    return verts@shear.T,faces
