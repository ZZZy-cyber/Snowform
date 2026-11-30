"""Observable leading-grain rebound and secondary ejecta, McElwaine et al. (2004)."""
import numpy as np
from scipy.stats import qmc

# Figure 11, digitized from the original axes. Angles are from the local bed.
SPEED = np.array([0.,.30,.40,.50,.60,.75,1.,1.25,1.5,2.,3.,4.5,5.])
ANGLE = np.array([0.,20.,35.,90.])
VISIBLE = np.array([[0,0,.101,.433,.694,.874,.961,.985,.992,.998,1,1,1],
                    [0,0,.021,.103,.254,.470,.637,.704,.741,.772,.793,.800,.801],
                    [0,0,.006,.041,.102,.228,.363,.430,.470,.507,.533,.544,.546],
                    [0,0,0,.010,.024,.050,.099,.135,.160,.192,.219,.230,.231]])


def make_table():
    """Return probability and conditional outgoing velocities in the tangential/normal plane.

    The camera's ellipse is applied before sampling the resolved branch. Table 4, Figure 7 and equations
    6 and 12 specify the rough-contact impulse. Figure 11 supplies the observed branch
    weight independently. Speed and exit angle are sampled jointly.
    """
    u, w = qmc.Sobol(d=2, scramble=True, seed=28465).random_base2(13).T
    # Uncensored fitted line, Fig. 7 (fresh snow). Using the plotted signed
    # distribution also preserves the observed peak on the negative side.
    e_axis = (np.arange(39,264,8)-172.5)/150.
    line = np.array([0,1,6,15,29,48,71,95,119,137,152,159,160,154,143,127,109,89,70,52,37,25,16,10,5,3,1,0,0])
    area = np.r_[0.,np.cumsum(.5*(line[1:]+line[:-1]))]
    e = np.interp(w,area/area[-1],e_axis)
    speeds = np.arange(101)*.05
    curves = np.array([np.interp(speeds, SPEED, row) for row in VISIBLE])
    table = np.zeros((91,len(speeds),129,2))
    for i in range(91):
        angle = np.deg2rad(i)
        phi = np.linspace(0., np.pi/2+angle, 601)
        density = np.maximum(np.cos(phi-angle),0.)**6.9 * np.sin(phi)**1.5
        cdf = np.r_[0., np.cumsum(density[1:]+density[:-1])]
        impulse = np.interp(u,cdf/cdf[-1],phi)
        projection = (1+e)*np.cos(impulse-angle)
        vt = np.cos(angle)-projection*np.cos(impulse)
        vn = -np.sin(angle)+projection*np.sin(impulse)
        visible_scale = (vt/.5)**2 + (vn/.25)**2
        for j,speed in enumerate(speeds):
            eligible = np.flatnonzero((vn>0)&(speed**2*visible_scale>=1))
            if not len(eligible): continue
            table[i,j,0,0] = np.interp(i,ANGLE,curves[:,j])
            idx = eligible[((.5+np.arange(128))*len(eligible)/128).astype(int)]
            table[i,j,1:,0] = vt[idx]
            table[i,j,1:,1] = vn[idx]
    return table
