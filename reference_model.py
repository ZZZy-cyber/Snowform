"""Closed, reference-projected pose meshes. Front coordinates are fitted to the two supplied views."""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import find_contours, approximate_polygon
from character import CUT, ORIGIN, smooth, unit

HERE=Path(__file__).resolve().parent
CAM_DIR=unit(np.array([0.,-11.,1.25]))
UP=np.array([0.,CAM_DIR[2],-CAM_DIR[1]])
RIGHT=np.array([1.,0.,0.])
DIST=np.hypot(11.,1.25)
N_CHUNKS=820
N_FILL=470

def mask_for(rgb,name):
    r,g,b=rgb.transpose(2,0,1)
    chroma=((r-b>.105)&(g-b>.044))|((g-b>.16)&(g-r>.015))
    dark=np.max(rgb,axis=2)
    mask=chroma|((dark<.52)&(ndi.distance_transform_edt(~chroma)<38))
    if name=='hold-belly':
        mask[1760:]&=(r[1760:]-b[1760:]>.27)|(dark[1760:]<.50)
    else:
        mask[1270:]&=(r[1270:]-b[1270:]>.16)|(dark[1270:]<.375)
    mask[:int(.065*len(mask))]=False
    labels,_=ndi.label(ndi.binary_closing(mask,iterations=2))
    mask=labels==np.argmax(np.bincount(labels.ravel())[1:])+1
    return ndi.binary_fill_holes(mask)

def sampled(img,xy):
    ij=np.rint(xy).astype(int)
    return img[ij[:,1].clip(0,img.shape[0]-1),ij[:,0].clip(0,img.shape[1]-1)]

def laugh(t):
    return sum(amp*np.exp(-((t-center)/width)**2) for center,width,amp in
               [(7.22,.15,.70),(7.59,.14,.90),(8.01,.16,1.),(8.47,.20,.80),(9.14,.22,1.14)])

class Pose:
    def __init__(self,name,seed):
        self.name=name; rng=np.random.default_rng(seed)
        self.file=HERE/'references'/(name+'.jpg')
        rgb=np.array(Image.open(self.file).convert('RGB'),dtype=np.float32)/255
        self.height,self.width=rgb.shape[:2]
        mask=mask_for(rgb,name)
        dist=ndi.distance_transform_edt(mask).astype('f')
        rows,cols=np.where(mask)
        self.baseline=float(rows.max())
        self.scale=(3.00 if name=='stance' else 3.26)/(self.baseline-rows.min())
        self.pivot=503. if name=='stance' else 606.
        # Dense silhouette samples plus internal vertices at the eyes, mouth and finger edges.
        contour=max(find_contours(mask,.5),key=len)[:,::-1]
        edge=approximate_polygon(contour,tolerance=.74)
        border=[]
        for a,b in zip(edge[:-1],edge[1:]):
            count=max(1,int(np.ceil(np.linalg.norm(a-b)/6)))
            border.extend(a+(b-a)*u/count for u in range(count))
        yy,xx=np.mgrid[4:self.height:15,4:self.width:15]
        pts=np.column_stack((xx.ravel(),yy.ravel())).astype(float)
        pts+=rng.uniform(-3.8,3.8,pts.shape); pts=pts[sampled(mask,pts)]
        special=[]
        if name=='hold-belly':
            # Dense lip rows follow the actual dark seam in the image.
            self.lip_x=np.arange(335,439)
            self.lip_y=np.array([385+np.argmin(rgb[385:420,x].mean(axis=1)) for x in self.lip_x])
            self.lip_y=ndi.median_filter(self.lip_y,size=5)
            for x in np.arange(324,452,3):
                cy=np.interp(x,self.lip_x,self.lip_y)
                special.extend((x,cy+dy) for dy in (-17,-8,-4,-2,0,2,4,8,17))
        pix=np.vstack((border,pts,np.array(special).reshape(-1,2)))
        pix=np.unique(np.round(pix,3),axis=0)
        tri=Delaunay(pix).simplices.copy()
        a,b,c=pix[tri[:,0]],pix[tri[:,1]],pix[tri[:,2]]
        keep=np.ones(len(tri),bool)
        soft_mask=ndi.binary_dilation(mask,iterations=1)
        for xy in [(a+b+c)/3,(a+b)/2,(b+c)/2,(a+c)/2]:
            keep &= sampled(soft_mask,xy)
        tri=tri[keep]
        # Group triangles into fitted chunks that continue into the snow simulation.
        many=rng.integers(0,len(rows),size=26000)
        possible=np.column_stack((cols[many],rows[many]))
        centers=[possible[0]]
        nearest=np.full(len(possible),np.inf)
        for _ in range(N_CHUNKS-1):
            nearest=np.minimum(nearest,np.sum((possible-centers[-1])**2,axis=1))
            centers.append(possible[np.argmax(nearest)])
        centers=np.array(centers)
        centers=centers[np.lexsort((centers[:,0],centers[:,1]//85))]
        labels=cKDTree(centers).query(pix[tri].mean(axis=1))[1]
        self.center_uv=centers
        self.center_depth=self.depth(centers,dist)*.45
        self.fill_uv=possible[rng.choice(len(possible),N_FILL,replace=False)]
        self.fill_depth=self.depth(self.fill_uv,dist)*rng.uniform(-.7,.7,N_FILL)
        uv=[]; depth=[]; faces=[]; ids=[]; which=[]; area=[]
        for k in range(N_CHUNKS):
            sub=tri[labels==k]
            original,inv=np.unique(sub,return_inverse=True)
            pix_k=pix[original]; mapped=inv.reshape(-1,3)
            # Image y points down, so reverse winding for the camera-facing surface.
            n=len(original); start=len(uv)
            front=mapped[:,::-1]
            faces.extend((front+start).tolist()); faces.extend((mapped+n+start).tolist())
            xy=pix_k[front]
            area.append(abs(np.cross(xy[:,1]-xy[:,0],xy[:,2]-xy[:,0])).sum()*.5)
            edges=np.concatenate((front[:,[0,1]],front[:,[1,2]],front[:,[2,0]]))
            _,i,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
            for a,b in edges[i[counts==1]]:
                faces.extend([[start+b,start+a,start+a+n],[start+b,start+a+n,start+b+n]])
            d=self.depth(pix_k,dist)
            uv.extend(pix_k); uv.extend(pix_k)
            depth.extend(d); depth.extend(-.79*d)
            ids.extend([k]*(2*n)); which.extend([1]*n+[0]*n)
        self.uv=np.asarray(uv); self.depths=np.array(depth); self.faces=np.asarray(faces,np.int32)
        self.ids=np.asarray(ids); self.front=np.array(which,bool)
        self.radius=np.clip(np.sqrt(np.array(area)/np.pi)*self.scale*.94,.026,.122)
        self.radius=np.r_[self.radius,rng.uniform(.080,.122,N_FILL)]
        # Extend edge texels into the background for clean silhouette antialiasing.
        self.mask=mask
        self.norm_uv=np.column_stack(((self.uv[:,0]+.5)/self.width,1-(self.uv[:,1]+.5)/self.height))

    def depth(self,uv,dist):
        d=sampled(dist,uv)*self.scale
        z=(self.baseline-uv[:,1])*self.scale
        width=.60 if self.name=='stance' else .57
        depth=.045+width*np.sqrt(1-np.exp(-np.maximum(d,0)/.27))
        # Snow feet rest on the reference plane, with a shallow profile at the soles.
        return depth*(.18+.82*smooth(.0,.21,z))

    def world(self,uv,depth,t):
        x=(uv[:,0]-self.pivot)*self.scale
        z=(self.baseline-uv[:,1])*self.scale
        if self.name=='stance':
            elbow=smooth(6.06,CUT,t)
            # Articulated withdrawal about the extended shoulder, before the camera cut.
            shoulder_x=(706-self.pivot)*self.scale
            shoulder_z=(self.baseline-474)*self.scale
            arm=smooth(710,877,uv[:,0])*(1-smooth(610,779,uv[:,1]))
            a=-.61*arm*elbow
            dx,dz=x-shoulder_x,z-shoulder_z
            x=shoulder_x+np.cos(a)*dx-np.sin(a)*dz
            z=shoulder_z+np.sin(a)*dx+np.cos(a)*dz
            z-=.054*elbow*smooth(.5,2.,z)
        else:
            pulse=laugh(t)
            breath=np.exp(-((t-6.94)/.13)**2)
            # The far cheek and lip follow the original narrow side-view smile.
            lip=np.interp(uv[:,0],self.lip_x,self.lip_y)
            dx=(uv[:,0]-386)/56; dy=uv[:,1]-lip
            mouth=np.maximum(0.,1-dx*dx)**.70*np.exp(-(dy/89)**2)
            z-=.071*pulse*mouth*np.tanh(dy/1.75)
            eye=np.exp(-((uv[:,0]-492)/85)**4-((uv[:,1]-304)/74)**4)
            z+=.53*pulse*eye*(uv[:,1]-304)*self.scale
            # Laughter compresses the abdomen, tips the upper body and leaves both feet planted.
            belly=np.exp(-((uv[:,1]-1110)/345)**2)
            x-=.058*pulse*belly
            h=smooth(.65,2.72,z)
            theta=(.11*pulse-.055*breath)*h
            dx=x-.01; dz=z-1.16
            x=.01+np.cos(theta)*dx-np.sin(theta)*dz
            z=1.16+np.sin(theta)*dx+np.cos(theta)*dz-.15*pulse*h+.055*breath*h
            depth=depth+.054*pulse*belly
        # Calibrated perspective rays preserve the traced silhouette and facial spacing.
        pivot_height=1.49
        if self.name=='hold-belly':
            # The reference places the far foot higher on screen. Move it back
            # along its camera rays so its sole rests on the same physical ground.
            depth=depth-.77*(1-smooth(520,620,uv[:,0]))*(1-smooth(.24,1.12,z))
        screen_point=x[:,None]*RIGHT+(z-pivot_height)[:,None]*UP
        return ORIGIN+np.array([0,0,pivot_height])+screen_point*(1-depth[:,None]/DIST)+depth[:,None]*CAM_DIR

    def targets(self,t):
        a=self.world(self.center_uv,self.center_depth,t)
        b=self.world(self.fill_uv,self.fill_depth,t)
        return np.vstack((a,b))

    def geometry(self,t,xyz,w):
        target=self.targets(t)
        full=self.world(self.uv,self.depths,t)
        # Each shell piece folds back into its original simulated clump on release.
        scale=smooth(.035,.99,w)[self.ids]
        return xyz[self.ids]+(full-target[self.ids])*scale[:,None]

class ReferenceModel:
    def __init__(self):
        self.poses=[Pose('stance',47),Pose('hold-belly',51)]
        self.count=N_CHUNKS+N_FILL
        self.radius=(self.poses[0].radius+self.poses[1].radius)*.5
        self.ref_centers=self.poses[0].targets(5.5)
    def pose(self,t): return self.poses[int(t>=CUT)]
    def targets(self,t): return self.pose(t).targets(t)
