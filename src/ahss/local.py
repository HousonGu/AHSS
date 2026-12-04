"""A positive similarity kernel with per-calendar-week residual mass."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax


class ResidualMemory:
    def __init__(self):
        self.centers = self.scale = None
        self.mass, self.errors = [], []

    def features(self,x):
        distances = cdist(x/self.scale,self.centers,metric="sqeuclidean")
        return softmax(-distances/(2*x.shape[1]),axis=1)

    def predict(self,x,kappa):
        if not self.mass:
            return np.zeros(len(x))
        phi = self.features(x)
        weekly = phi @ np.asarray(self.mass).T
        total = weekly.sum(1)
        eff = total**2 / np.maximum((weekly**2).sum(1),1e-300)
        return eff/(eff+kappa)*(phi @ np.sum(self.errors,axis=0))/np.maximum(total,1e-300)

    def update(self,x,residual):
        if not len(x):
            return
        if self.centers is None:
            self.scale = np.maximum(x.std(0),0.1)
            ix = np.linspace(0,len(x)-1,min(24,len(x)),dtype=int)
            self.centers = x[ix]/self.scale
        phi = self.features(x)
        self.mass.append(phi.sum(0))
        self.errors.append(residual @ phi)

    def snapshot(self):
        if self.centers is None:
            return {}
        return dict(centers=self.centers,kernel_scale=self.scale,mass=np.array(self.mass),
                    errors=np.array(self.errors))

    def restore(self,state):
        if "centers" in state:
            self.centers,self.scale=state["centers"],state["kernel_scale"]
            self.mass,self.errors=list(state["mass"]),list(state["errors"])
