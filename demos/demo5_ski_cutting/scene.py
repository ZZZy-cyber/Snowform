"""SI geometry shared by the collider, optical scene and preview, +X tip, +Y low edge."""
import numpy as np

LENGTH = 1.66
# Fitted stations include rounded shovel/tail; half-width in metres.
STATIONS = np.array([-.83,-.825,-.81,-.775,-.72,-.62,-.35,0,.38,.59,.68,.75,.795,.818,.83])
WIDTHS = np.array([.001,.025,.050,.059,.063,.061,.056,.052,.058,.067,.0715,.067,.052,.027,.001])
PHYSICAL_DURATION = 2.60
SAMPLES = 181

def half_width(u):
    return np.interp(u, STATIONS, WIDTHS)

def rocker(u):
    u = np.asarray(u)
    return .117*np.maximum((u-.535)/.295,0.)**2+.043*np.maximum((-.65-u)/.18,0.)**2

def thickness(u):
    u = np.asarray(u)
    return .0045+.010*np.maximum(0.,1-(u/.80)**2)

def terrain(x, y):
    """Height of undisturbed bed. Continuous across active patch boundaries."""
    x,y=np.asarray(x),np.asarray(y)
    return (-.029*x+.029*np.sin(1.18*x+.64*y)+.020*np.sin(1.42*y-.38*x)
            +.010*np.sin(2.9*x-1.4*y+.6)+.004*np.cos(4.7*y+2.5*x))

def smooth(q):
    q=np.clip(q,0.,1.)
    return q*q*(3-2*q)

def motion(t):
    # A braking traverse; forward translation continues after the outside edge unloads.
    t=np.asarray(t)
    braking=np.clip(t-.62,0,.8)
    x=-4.4+7.2*t-2.10*braking**2-3.36*np.maximum(0.,t-1.42)
    y=-.75+.15*t+1.09*smooth((t-.18)/1.1)+.11*np.maximum(t-1.28,0.)
    turn=smooth((t-.14)/.58)
    exit_turn=smooth((t-.98)/.66)
    roll=np.radians(-5.-47.*turn+42.*exit_turn)
    yaw=np.radians(3.-65.*turn+45.*exit_turn)
    load=smooth((t-.12)/.39)*(1.-smooth((t-.99)/.44))
    # Tip weighting is progressively replaced by heel support through braking.
    # Releasing the highest edge load before the turn finishes thins the tail of the fan.
    pressure_share=.76+.24*np.exp(-((t-.67)/.18)**2)-.16*smooth((t-.75)/.26)
    penetration=.093*pressure_share*load-.035*(1.-load)
    z=terrain(x,y)-penetration-np.sin(roll)*.054
    # Local running surface under the binding is the origin, before adding rocker.
    pitch=np.arctan(-.029+.03422*np.cos(1.18*x+.64*y)
                   -.0076*np.cos(1.42*y-.38*x)+.029*np.cos(2.9*x-1.4*y+.6)
                   -.010*np.sin(4.7*y+2.5*x))
    pitch+=np.radians(-1.1+2.8*smooth((t-.40)/.54))*load
    return x,y,z,yaw,roll,pitch

def pose(t):
    x,y,z,yaw,roll,pitch=motion(t)
    cy,sy,cr,sr,cp,sp=np.cos(yaw),np.sin(yaw),np.cos(roll),np.sin(roll),np.cos(pitch),np.sin(pitch)
    a=np.array([cy*cp,sy*cp,sp])
    b=np.array([-sy*cr-cy*sp*sr,cy*cr-sy*sp*sr,cp*sr])
    c=np.array([sy*sr-cy*sp*cr,-cy*sr-sy*sp*cr,cp*cr])
    return np.array([x,y,z]),np.stack([a,b,c],axis=1)
