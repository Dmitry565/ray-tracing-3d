import numpy as np
import matplotlib.pyplot as plt
print("Введите начальные координаты")
x0 = float(input())
y0 = float(input())
z0 = float(input())
print("Введите направление луча")
px0 = float(input())
py0 = float(input())
pz0 = float(input())
Nx, Ny, Nz = 100, 100, 100
velocity_model = np.zeros((Nx, Ny, Nz))#будем считать что скорость завтсть только  от глубины
Model_path="model.npy"
velocity_model = np.load(Model_path)
Nx, Ny, Nz = velocity_model.shape
N =1.0/velocity_model

def get_velocity(x,y,z): #ищем скорость
    ix=int(np.floor(x)) #координаты левого нижнего угла в кубик; получили индексы левого нижнего ближнего
    iy=int(np.floor(y))
    iz=int(np.floor(z))
    if ix < 0 or ix >=Nx-1 or iy < 0 or iy >=Ny-1 or iz < 0 or iz >= Nz-1:
        return None # вышелели из модели
    xd = x -ix #доля прохождения в глубину
    yd = y - iy
    zd = z -iz
    c000 = velocity_model[ix,iy,iz]
    c100 = velocity_model[ix+1,iy,iz]
    c010 = velocity_model[ix,iy+1,iz]
    c110 = velocity_model[ix+1,iy+1,iz]
    c001 = velocity_model[ix,iy,iz+1]
    c101 = velocity_model[ix+1,iy,iz+1]
    c011 = velocity_model[ix,iy+1,iz+1]
    c111 = velocity_model[ix+1,iy+1,iz+1]
    c00 = c000*(1-xd)+c100*xd #смешиваем по оси Х
    c01 = c010*(1-xd)+c110*xd
    c10 = c001*(1-xd)+c101*xd
    c11 = c011*(1-xd)+c111*xd
    c0 = c00*(1-yd)+c01*yd
    c1 = c10*(1-yd)+c11*yd
    return c0*(1-zd)+c1*zd
def get_gradient(x,y,z):
    ix = int(np.floor(x))
    iy = int(np.floor(y))
    iz = int(np.floor(z))
    if ix<0 or ix>=Nx-1 or iy<0 or iy>=Ny-1 or iz<0 or iz>=Nz-1:
        return 0.0, 0.0, 0.0
    xl, xr = ix, ix+1
    yl, yr = iy, iy+1
    zl, zr = iz, iz+1
    n000=N[ix,iy,iz]
    n100=N[ix+1,iy,iz]
    n010=N[ix,iy+1,iz]
    n110=N[ix+1,iy+1,iz]
    n001=N[ix,iy,iz+1]
    n101=N[ix+1,iy,iz+1]
    n011=N[ix,iy+1,iz+1]
    n111=N[ix+1,iy+1,iz+1]
    d=(xr-xl)*(yr-yl)*(zr-zl)
    dndx=(-n000*(yr-y)*(zr-z)+n100*(yr-y)*(zr-z)-n010*(y-yl)*(zr-z)+n110*(y-yl)*(zr-z)-n001*(yr-y)*(z-zl)+n101*(yr-y)*(z-zl)-n011*(y-yl)*(z-zl)+n111*(y-yl)*(z-zl))/d
    dndy=(-n000*(xr-x)*(zr-z)+n010*(xr-x)*(zr-z)-n100*(x-xl)*(zr-z)+n110*(x-xl)*(zr-z)-n001*(xr-x)*(z-zl)+n011*(xr-x)*(z-zl)-n101*(x-xl)*(z-zl)+n111*(x-xl)*(z-zl))/d
    dndz=(-n000*(xr-x)*(yr-y)+n001*(xr-x)*(yr-y)-n010*(xr-x)*(y-yl)+n011*(xr-x)*(y-yl)-n100*(x-xl)*(yr-y)+n101*(x-xl)*(yr-y)-n110*(x-xl)*(y-yl)+n111*(x-xl)*(y-yl))/d
    return dndx, dndy, dndz
#вроде модель создалась
#начинаем само трассирование
x = x0 #координаты
y = y0
z = z0
px = px0# направление луча
py = py0
pz = pz0
ray_x=[x]
ray_y=[y]
ray_z=[z]
#шаг по лучу
hag = 0.5
step=0
max_step=30000
while step < max_step:
    v_current = get_velocity(x,y,z) #скорость в данной точке
    if v_current is None:
        print(f"Луч вылетел из модели в точке:({x:.2f},{y:.2f},{z:.2f}) на шаге {step}")
        break
    dndx, dndy, dndz = get_gradient(x,y,z)
    px = px+hag*dndx
    py = py+hag*dndy
    pz = pz+hag*dndz
    x_nev = x + hag*v_current*px # считаем новые координаты
    y_nev = y + hag*v_current*py
    z_nev = z + hag*v_current*pz
    x=x_nev #обновляем координаты
    y=y_nev
    z=z_nev
    ray_x.append(x) #сохранить в список
    ray_y.append(y)
    ray_z.append(z)
    step += 1
#картинка
fig, ax = plt.subplots(figsize=(10, 10)) #график
im = ax.imshow(velocity_model[:,Ny//2,:].T, cmap="viridis",origin="upper", extent=[0, Nx, Nz, 0])
plt.colorbar(im, ax=ax, label="Скорость")
ax.plot(ray_x, ray_z, color="red", label="Луч")
ax.set_xlabel('Координата Х')
ax.set_ylabel('Глубина Z')
ax.set_title("Трассирование лучей")
ax.legend()
ax.grid(True)
plt.show()