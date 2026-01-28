import matplotlib.pyplot as plt
import numpy as np

# --- パラメータ設定 ---
nx, ny = 120, 60
tau_f, tau_g = 0.6, 0.8
k_react = 0.1  # ウェーハ表面の反応速度
u_inlet = -0.05  # 流入速度

# D2Q9 定数
w = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]


# --- 修正された平衡分布関数 ---
def get_equilibrium(rho_or_conc, u, weights, cx, cy):
    # 入力がスカラー（数値）でも配列でも動くように np.asarray を使用
    val = np.asarray(rho_or_conc)
    usq = u[0] ** 2 + u[1] ** 2
    eq = np.zeros((9,) + val.shape)
    for i in range(9):
        cu = cx[i] * u[0] + cy[i] * u[1]
        eq[i] = weights[i] * val * (1 + 3 * cu + 4.5 * cu**2 - 1.5 * usq)
    return eq


# --- 初期化 ---
f = np.ones((9, nx, ny)) * w[:, None, None]
g = np.zeros((9, nx, ny))

# --- 描画準備 ---
plt.ion()
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [2, 1]}
)
im = ax1.imshow(np.zeros((nx, ny)).T, origin="lower", cmap="plasma", vmin=0, vmax=0.6)
ax1.set_title("CVD Chamber: Multi-Pore & Exhaust System")
plt.colorbar(im, ax=ax1, label="Concentration")

(line,) = ax2.plot(np.zeros(nx), color="blue", lw=2)
ax2.set_ylim(0, 0.6)
ax2.set_xlabel("Wafer Position")
ax2.set_ylabel("Conc")

# --- メインループ ---
try:
    while plt.fignum_exists(fig.number):
        for _ in range(15):
            rho = np.sum(f, axis=0)
            u_val = np.stack(
                [
                    np.sum(f * cx[:, None, None], axis=0) / rho,
                    np.sum(f * cy[:, None, None], axis=0) / rho,
                ]
            )
            conc = np.sum(g, axis=0)

            # 衝突ステップ
            f += -(f - get_equilibrium(rho, u_val, w, cx, cy)) / tau_f
            g += -(g - get_equilibrium(conc, u_val, w, cx, cy)) / tau_g

            # 3. 境界条件 (4つの孔)
            hole = [i * nx // 20 for i in range(5)]
            for hole_x in hole:
                inlet = slice(hole_x - 1, hole_x + 1)
                u_val[0, inlet, ny - 1] = 0.0
                u_val[1, inlet, ny - 1] = u_inlet
                rho[inlet, ny - 1] = 1.0
                # 修正ポイント: 数値ではなく、サイズが一致する配列を渡す
                f[:, inlet, ny - 1] = get_equilibrium(
                    rho[inlet, ny - 1], u_val[:, inlet, ny - 1], w, cx, cy
                )

                conc_source = np.ones_like(rho[inlet, ny - 1])  # 配列として作成
                g[:, inlet, ny - 1] = get_equilibrium(
                    conc_source, u_val[:, inlet, ny - 1], w, cx, cy
                )

            # 4. ストリーミング
            for i in range(9):
                f[i] = np.roll(np.roll(f[i], cx[i], axis=0), cy[i], axis=1)
                g[i] = np.roll(np.roll(g[i], cx[i], axis=0), cy[i], axis=1)

            # 5. 反応・壁・排気境界
            for i in range(9):
                # ウェーハ反応 (下端の中央部)
                f[i, :, 0] = f[opposite[i], :, 0]
                g[i, :, 0] = g[opposite[i], :, 0] * (1.0 - k_react)

                # 排気口 (左右の下端付近を開放するイメージ)
                # 左右の壁（y>10の部分）はBounce-back、下方のy<10は流出
                f[i, [0, -1], 10:] = f[opposite[i], [0, -1], 10:]
                g[i, [0, -1], 10:] = g[opposite[i], [0, -1], 10:]

        # 表示更新
        conc = np.sum(g, axis=0)
        im.set_array(conc.T)
        line.set_ydata(conc[:, 1])

        wafer_conc = conc[10:-10, 1]
        uniformity = (
            (np.std(wafer_conc) / np.mean(wafer_conc)) * 100
            if np.mean(wafer_conc) > 0
            else 0
        )
        ax2.set_title(f"Uniformity: {uniformity:.2f}% (R/Avg) | Exhaust: Active")

        plt.pause(0.01)

except Exception as e:
    print(f"Simulation stopped: {e}")
