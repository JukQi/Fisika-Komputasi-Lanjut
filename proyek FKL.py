import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ==============================================================================
# 1. PARAMETER FISIS & GRID
# ==============================================================================
Lx, Ly = 0.20, 0.20  # 20 cm x 20 cm
c = 3000.0           # Cepat rambat pada padatan (3000 m/s)

Nx, Ny = 151, 151    # Grid optimal untuk kelancaran animasi
dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)

# Syarat CFL (Courant Number C = 0.5)
C = 0.5
dt = C / (c * np.sqrt((1.0 / dx**2) + (1.0 / dy**2)))

# Target waktu simulasi: 100 mikrodetik
t_max = 100e-6       # 100 us
Nt = int(np.ceil(t_max / dt))

# Koordinat & Mask Rongga
x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)
X, Y = np.meshgrid(x, y, indexing='ij')

x_defect, y_defect, r_defect = 0.10, 0.10, 0.025
cavity_mask = ((X - x_defect)**2 + (Y - y_defect)**2) <= (r_defect**2)

# Array gelombang
u_prev = np.zeros((Nx, Ny))
u_curr = np.zeros((Nx, Ny))
u_next = np.zeros((Nx, Ny))

# Transduser di permukaan atas
src_x = int(Nx / 2)
src_y = int(Ny * 0.85)

# Ricker Wavelet
f0 = 80e3  # Frekuensi 80 kHz
t0 = 1.2 / f0


def ricker_source(t):
    tau = np.pi * f0 * (t - t0)
    return (1.0 - 2.0 * tau**2) * np.exp(-tau**2)


# Konstanta Beda Hingga
rx = (c * dt / dx)**2
ry = (c * dt / dy)**2

# ==============================================================================
# 2. HITUNG SELURUH SIMULASI & SIMPAN FRAME TERLEBIH DAHULU
# ==============================================================================
frames = []
stride = 4  # Simpan setiap 4 langkah waktu (~107 frame, ringan & mulus)

for n in range(Nt):
    current_time = n * dt

    # Injeksi pulsa
    u_curr[src_x, src_y] += ricker_source(current_time)

    # Beda Hingga Orde-2
    laplacian = (
        rx * (u_curr[2:, 1:-1] - 2.0 * u_curr[1:-1, 1:-1] + u_curr[:-2, 1:-1])
        + ry * (u_curr[1:-1, 2:] - 2.0 * u_curr[1:-1, 1:-1] + u_curr[1:-1, :-2])
    )
    u_next[1:-1, 1:-1] = (
        2.0 * u_curr[1:-1, 1:-1] - u_prev[1:-1, 1:-1] + laplacian
    )

    # Kondisi Batas
    u_next[cavity_mask] = 0.0
    u_next[0, :] = 0.0
    u_next[-1, :] = 0.0
    u_next[:, 0] = 0.0
    u_next[:, -1] = 0.0

    if n % stride == 0 or n == Nt - 1:
        frames.append((current_time, u_next.copy()))

    # Geser matriks waktu
    u_prev[:, :] = u_curr[:, :]
    u_curr[:, :] = u_next[:, :]

# ==============================================================================
# 3. SETUP FIGURE & RENDER ANIMASI + EKSPOR GIF
# ==============================================================================
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(
    frames[0][1].T,
    origin='lower',
    extent=[0, Lx * 100, 0, Ly * 100],
    cmap='seismic',
    vmin=-0.15,
    vmax=0.15,
    animated=True
)

circle = plt.Circle(
    (x_defect * 100, y_defect * 100),
    r_defect * 100,
    color='black',
    alpha=0.7,
    label='Rongga Udara'
)
ax.add_patch(circle)
ax.plot(x[src_x] * 100, y[src_y] * 100, 'rv', markersize=9, label='Transduser')

title_obj = ax.set_title("Animasi Gelombang Ultrasonik (t = 0.00 $\\mu$s)", fontsize=11, fontweight='bold')
ax.set_xlabel("x (cm)")
ax.set_ylabel("y (cm)")
ax.legend(loc='upper right')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Amplitudo')


def update(idx):
    t_val, field = frames[idx]
    im.set_array(field.T)
    title_obj.set_text(f"Animasi Gelombang Ultrasonik (t = {t_val * 1e6:.2f} $\\mu$s)")
    return [im, title_obj]


ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=45, blit=False, repeat=True)

# Simpan GIF tepat di folder yang sama dengan file .py ini
script_dir = os.path.dirname(os.path.abspath(__file__))
output_gif = os.path.join(script_dir, "simulasi_ultrasonik_100us.gif")

ani.save(output_gif, writer='pillow', fps=20)
print(f"Total waktu simulasi: {frames[-1][0] * 1e6:.2f} us ({len(frames)} frame)")
print(f"GIF berhasil disimpan di: {output_gif}")

plt.show()