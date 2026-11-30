"""Continuous speed ramp from release, with the strongest slow motion over water entry."""

# Screen seconds, physical seconds per screen second. Cubic velocity, integrated exactly.
KEYS=((0.,.5),(.12,.5),(.35,.20),(1.45,.20),(1.90,.50),(2.,.50),(2.55,1.))
def clock(s):
    if s<0:raise ValueError('Negative screen time')
    t=0.
    for (a,va),(b,vb) in zip(KEYS,KEYS[1:]):
        h=b-a
        if s<=b:
            u=(s-a)/h
            return t+h*(va*u+(vb-va)*(u**3-.5*u**4))
        t+=h*(va+vb)/2
    return t+s-KEYS[-1][0]
