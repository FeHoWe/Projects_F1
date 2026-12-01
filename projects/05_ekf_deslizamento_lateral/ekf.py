"""Filtro de Kalman Estendido (EKF) para estimar o ângulo de deslizamento lateral.

Estado   x = [vy, r, b_g]   (velocidade lateral, taxa de guinada, bias do giroscópio)
Entrada  δ (ângulo de esterçamento), vx (velocidade longitudinal medida)
Medidas  z = [r_giroscópio, ay_acelerômetro]
         h(x) = [r + b_g,  (Fy_f cosδ + Fy_r)/m]      <- não linear nos pneus
"""
import numpy as np


class EKF:
    def __init__(self, car, dt, q=(0.8, 0.3, 1e-4), r_meas=(0.004, 0.2), p0=(0.5, 0.05, 0.01)):
        self.car, self.dt = car, dt
        self.Q = np.diag([q[0] ** 2 * dt, q[1] ** 2 * dt, q[2] ** 2 * dt])
        self.R = np.diag(np.square(r_meas))
        self.x = np.zeros(3)
        self.P = np.diag(np.square(p0))

    # --- modelo de processo (RK2 / Heun) e de medida
    def f(self, x, delta, vx):
        s = x[:2]
        k1 = self.car.deriv(s, delta, vx)
        k2 = self.car.deriv(s + self.dt * k1, delta, vx)
        return np.array([*(s + 0.5 * self.dt * (k1 + k2)), x[2]])

    def h(self, x, delta, vx):
        return np.array([x[1] + x[2], self.car.ay(x[:2], delta, vx)])

    @staticmethod
    def jac(fun, x, eps=1e-6):
        f0 = fun(x); J = np.zeros((len(f0), len(x)))
        for i in range(len(x)):
            xp = x.copy(); xp[i] += eps
            J[:, i] = (fun(xp) - f0) / eps
        return J

    def step(self, z, delta, vx):
        # predição
        F = self.jac(lambda s: self.f(s, delta, vx), self.x)
        self.x = self.f(self.x, delta, vx)
        self.P = F @ self.P @ F.T + self.Q
        # atualização
        H = self.jac(lambda s: self.h(s, delta, vx), self.x)
        y = z - self.h(self.x, delta, vx)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T    # forma de Joseph
        nis = float(y @ np.linalg.solve(S, y))
        return nis


class FusionEKF:
    """EKF de fusão cinemática + dinâmica (a solução robusta a erro de pneu).

    Estado   x = [vy, b_g, b_a]  (velocidade lateral, bias do giroscópio, bias do acelerômetro)
    Processo (CINEMÁTICO, sem modelo de pneu): vy' = (ay_m − b_a) − vx (r_m − b_g)
             -> excelente no curto prazo, mas deriva com os biases.
    Medida   (DINÂMICA): o modelo de pneu deve explicar a aceleração medida:
             ay_m = ay_pneu(vy, r_m − b_g, δ) + b_a + ruído
             -> âncora de longo prazo; seu ruído R é INFLADO para refletir o erro do modelo.
    """
    def __init__(self, car, dt, q=(0.15, 5e-4, 5e-3), r_model=1.5, p0=(0.5, 0.01, 0.1)):
        self.car, self.dt = car, dt
        self.Q = np.diag([q[0] ** 2 * dt, q[1] ** 2 * dt, q[2] ** 2 * dt])
        self.R = np.array([[r_model ** 2]])
        self.x = np.zeros(3)
        self.P = np.diag(np.square(p0))

    def step(self, r_m, ay_m, delta, vx):
        dt = self.dt
        fk = lambda s: np.array([s[0] + dt * ((ay_m - s[2]) - vx * (r_m - s[1])), s[1], s[2]])
        F = EKF.jac(fk, self.x)
        self.x = fk(self.x); self.P = F @ self.P @ F.T + self.Q
        h = lambda s: np.array([self.car.ay(np.array([s[0], r_m - s[1]]), delta, vx) + s[2]])
        H = EKF.jac(h, self.x)
        y = np.array([ay_m]) - h(self.x)
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(3)
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        return float(y @ np.linalg.solve(S, y))
