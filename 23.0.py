import numpy as np
import matplotlib.pyplot as plt


#модели
models_list=[
    {"file": "VelModel2dYurubchen_cut_z275_x1501 (1).dat",
     "nx": 1501,
     "nz": 275,
     "out_txt": "rays_Yurubchen.txt",
     "out_png": "plot_Yurubchen.png"},
    {"file": "2dVelModel_SEG_Salt_210_676 (1).dat",
     "nx": 676,
     "nz": 210,
     "out_txt": "rays_SEG_Salt.txt",
     "out_png": "plot_SEG_Salt.png"}
]
dx, dy, dz = 10.0,10.0, 10.0  #шаг сетки
x0, y0, z0 = 0.0, 0.0, 0.0 #источник в 0
print("Введите количество лучей, которые будут отображаться на графике")
num_rays=int(input())

d = dx*dy*dz #вычислили объём ячейки, убрал из цикла по совету преподавателя
#создаём модульную функцию get_velocity, которая явл. трилинейной интерполяцией.
#она находит 8 вершин вокруг точки, считаем доли смещения и интерполирует по Х и по У и Z.
def get_velocity(x,y,z,vel_model, step_x,step_y, step_z): #ищем скорость
    nx, ny, nz = vel_model.shape
    ix=int(np.floor(x/step_x)) #координаты левого нижнего угла в кубик; получили индексы левого нижнего ближнего
    iy=int(np.floor(y/step_y))
    iz=int(np.floor(z/step_z))
    if ix < 0 or ix >=nx-1 or iy < 0 or iy >=ny-1 or iz < 0 or iz >= nz-1:
        return None # вышелели из модели
    xd = (x -ix*step_x)/step_x #доля прохождения в глубину
    yd = (y - iy*step_y)/step_y
    zd = (z -iz*step_z)/step_z

    c000 = vel_model[ix,iy,iz]
    c100 = vel_model[ix+1,iy,iz]
    c010 = vel_model[ix,iy+1,iz]
    c110 = vel_model[ix+1,iy+1,iz]
    c001 = vel_model[ix,iy,iz+1]
    c101 = vel_model[ix+1,iy,iz+1]
    c011 = vel_model[ix,iy+1,iz+1]
    c111 = vel_model[ix+1,iy+1,iz+1]

    c00 = c000*(1-xd)+c100*xd #смешиваем по оси Х
    c01 = c010*(1-xd)+c110*xd
    c10 = c001*(1-xd)+c101*xd
    c11 = c011*(1-xd)+c111*xd

    c0 = c00*(1-yd)+c01*yd
    c1 = c10*(1-yd)+c11*yd

    return c0*(1-zd)+c1*zd
#создаём get_gradient аналитический градиент медленности. Считаем частные производные от трилинейного
# полинома внутри ячейки по значениям медленностей в её 8 ячейках
def get_gradient(x,y,z,slowness_madel, step_x,step_y, step_z,cell_volume):
    nx,ny,nz = slowness_madel.shape

    ix = int(np.floor(x/step_x))
    iy = int(np.floor(y/step_y))
    iz = int(np.floor(z/step_z))

    if ix<0 or ix>=nx-1 or iy<0 or iy>=ny-1 or iz<0 or iz>=nz-1:
        return 0.0, 0.0, 0.0
    xl, xr = ix*step_x, (ix+1)*step_x
    yl, yr = iy*step_y, (iy+1)*step_y
    zl, zr = iz*step_z, (iz+1)*step_z

    n000=slowness_madel[ix,iy,iz]
    n100=slowness_madel[ix+1,iy,iz]
    n010=slowness_madel[ix,iy+1,iz]
    n110=slowness_madel[ix+1,iy+1,iz]
    n001=slowness_madel[ix,iy,iz+1]
    n101=slowness_madel[ix+1,iy,iz+1]
    n011=slowness_madel[ix,iy+1,iz+1]
    n111=slowness_madel[ix+1,iy+1,iz+1]

    dndx=(-n000*(yr-y)*(zr-z)+n100*(yr-y)*(zr-z)-n010*(y-yl)*(zr-z)+n110*(y-yl)*(zr-z)-n001*(yr-y)*(z-zl)+n101*(yr-y)*(z-zl)-n011*(y-yl)*(z-zl)+n111*(y-yl)*(z-zl))/cell_volume
    dndy=(-n000*(xr-x)*(zr-z)+n010*(xr-x)*(zr-z)-n100*(x-xl)*(zr-z)+n110*(x-xl)*(zr-z)-n001*(xr-x)*(z-zl)+n011*(xr-x)*(z-zl)-n101*(x-xl)*(z-zl)+n111*(x-xl)*(z-zl))/cell_volume
    dndz=(-n000*(xr-x)*(yr-y)+n001*(xr-x)*(yr-y)-n010*(xr-x)*(y-yl)+n011*(xr-x)*(y-yl)-n100*(x-xl)*(yr-y)+n101*(x-xl)*(yr-y)-n110*(x-xl)*(y-yl)+n111*(x-xl)*(y-yl))/cell_volume
    return dndx, dndy, dndz

for model_info in models_list:
    filename = model_info["file"]
    Nx=model_info["nx"]
    Nz=model_info["nz"]
    Ny=2
    print(f"Обработка модели: {filename} (Nx={Nx}, Nz={Nz})")

    raw_data=np.fromfile(filename, dtype=np.float32)
    vel_2d = raw_data.reshape((Nx,Nz))

    velocity_model = np.repeat(vel_2d[:, np.newaxis, :],Ny,axis=1)
    N = 1.0/velocity_model

    v0 = get_velocity(x0,y0,z0,velocity_model,dx,dy,dz)
    if v0 is None:
        raise ValueError("ачальная точка находится за границами модели")
    n0 = 1.0/v0

    angles = np.linspace(0.0,np.pi/2, num_rays)
    hag = 0.5*min(dx,dz)
    max_step=30000

    all_rays_x=[]
    all_rays_y=[]
    all_rays_z=[]
    all_lengths=[]
    all_times=[]

    for i in range(len(angles)):
        angle = angles[i]
        #вроде модель создалась
        #начинаем само трассирование веера лучей от 0 до 90 градусов из точки (0,0,0)
        x,y,z = x0,y0,z0

        px = n0*np.sin(angle)# направление луча, вместе с нормировкой
        py = 0.0
        pz = n0*np.cos(angle)

        ray_x=[x]
        ray_y=[y]
        ray_z=[z]
        #шаг по лучу
        tau = 0.0
        total_lenght=0.0
        step=0

        while step < max_step: # двигаем луч с шагом, пока луч не вылетит за границу модели
            # также как цикл закончится в общий список мы записываем итоговую траекторию, длину и время
            # пробега одного луча
            # сдесь поправили код, тк он записывал в общий список не итоговый луч, а луч в каждой точке
            v_current = get_velocity(x,y,z,velocity_model,dx,dy,dz) #скорость в данной точке
            if v_current is None:
                break
            dndx, dndy, dndz = get_gradient(x,y,z,N,dx,dy,dz,d)
            x_nev = x + hag*v_current*px # считаем новые координаты со старыми направлениями
            y_nev = y + hag*v_current*py
            z_nev = z + hag*v_current*pz
            px = px+hag*dndx# обновляем само направлени луча
            py = py+hag*dndy
            pz = pz+hag*dndz
            #посчитаем длину отрезка и время прохождения волны
            v_next = get_velocity(x_nev,y_nev,z_nev,velocity_model,dx,dy,dz)
            if v_next is not None:
                dl=np.sqrt((x_nev-x)**2 + (y_nev-y)**2+(z_nev-z)**2)
                dt = dl/((v_current+v_next)/2.0)
                total_lenght += dl
                tau += dt
            x=x_nev #обновляем координаты
            y=y_nev
            z=z_nev
            ray_x.append(x) #сохранить в список
            ray_y.append(y)
            ray_z.append(z)
            step += 1
        all_rays_x.append(ray_x)
        all_rays_y.append(ray_y)
        all_rays_z.append(ray_z)
        all_lengths.append(total_lenght)
        all_times.append(tau)

        print(f"Луч номер{i+1}: точек= {len(ray_x)} длина = {total_lenght:.2f}м время={tau:.5f}с")

    #записываем в файл модификация 2
    with open(model_info["out_txt"],"w",encoding="utf-8") as f:
        f.write(f"Модель:{filename} (Nx={Nx}, Nz={Nz}, dx={dx}, dz={dz})\n")
        f.write(f"Всего лучей: {len(all_rays_x)}\n")
        f.write("="*55+"\n\n")

        for i in range(len(all_rays_x)):
            num_points = len(all_rays_x[i])
            f.write(f"Луч номер: {i+1}:\n")
            f.write(f"Координаты точек: {num_points}\n")
            f.write(f"Длина луча: {all_lengths[i]:.4f} м\n")
            f.write(f"Время пробега: {all_times[i]:.6f} с\n")
            f.write(f"Координаты точек (x,y,z):\n")

            for j in range(num_points):
                f.write(f"   {all_rays_x[i][j]:.4f},   {all_rays_y[i][j]:.4f},   {all_rays_z[i][j]:.4f}\n")

            f.write("\n")
    print(f"Файл сохранён: {model_info['out_txt']}")

    #рисуем визуализацию
    fig, ax = plt.subplots(figsize=(12, 6)) #график
    extent_meters = [0,Nx*dz,Nz*dz,0]
    im = ax.imshow(velocity_model[:,0,:].T, cmap="viridis",origin="upper", extent=extent_meters, aspect="auto")
    plt.colorbar(im, ax=ax, label="Скорость (м/с)")

    for i in range(len(all_rays_x)):
        if i ==0:
            ax.plot(all_rays_x[i],all_rays_z[i], color="yellow", linewidth=1.2, label="Лучи")
        else:
            ax.plot(all_rays_x[i], all_rays_z[i], color="yellow", linewidth=1.2)


    ax.scatter([x0], [z0], color="red", s=60, zorder=5,label="Источник (0,0)")
    ax.set_xlabel('Координата Х (м)')
    ax.set_ylabel('Глубина Z (м)')
    ax.set_title(f"Трассирование лучей: {filename}")
    ax.legend()
    ax.grid(True)
    plt.savefig(model_info["out_png"])
    plt.show()


