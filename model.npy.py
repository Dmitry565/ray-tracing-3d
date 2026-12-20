import numpy as np
Nx, Ny, Nz = 100,100,100
dx,dy,dz=10.0,10.0,10.0
V = np.zeros((Nx, Ny, Nz))
for iz in range(Nz):
    V[:,:,iz]= 1.5+iz*0.1
np.save("model.npy", V)
print("model.npu создан")