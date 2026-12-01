"""Modelo bicicleta não linear (pneus Pacejka) — usado como 'realidade' simulada
e, com parâmetros ERRADOS de propósito, como modelo interno do EKF."""
from dataclasses import dataclass, replace
import numpy as np

G, RHO = 9.81, 1.225


@dataclass
class Car:
    m: float = 800.0
    Iz: float = 1000.0
    a: float = 1.6          # CG -> eixo dianteiro
    b: float = 2.0          # CG -> eixo traseiro
    mu: float = 1.9
    B: float = 10.0         # rigidez Pacejka
    C: float = 1.4
    E: float = -0.5
    cla: float = 3.0        # m² (downforce), 40 % na frente / 60 % atrás
    front_aero: float = 0.4

    def loads(self, vx):
        L = self.a + self.b
        df = 0.5 * RHO * self.cla * vx ** 2
        fzf = self.m * G * self.b / L + self.front_aero * df
        fzr = self.m * G * self.a / L + (1 - self.front_aero) * df
        return fzf, fzr

    def pacejka(self, alpha, fz):
        D = self.mu * fz
        Ba = self.B * alpha
        return D * np.sin(self.C * np.arctan(Ba - self.E * (Ba - np.arctan(Ba))))

    def forces(self, vy, r, delta, vx):
        """Forças laterais (dianteira projetada no corpo, traseira) para o estado dado."""
        af = delta - np.arctan2(vy + self.a * r, vx)
        ar = -np.arctan2(vy - self.b * r, vx)
        fzf, fzr = self.loads(vx)
        return self.pacejka(af, fzf) * np.cos(delta), self.pacejka(ar, fzr)

    def deriv(self, x, delta, vx):
        vy, r = x[0], x[1]
        fyf, fyr = self.forces(vy, r, delta, vx)
        return np.array([(fyf + fyr) / self.m - vx * r, (self.a * fyf - self.b * fyr) / self.Iz])

    def ay(self, x, delta, vx):
        fyf, fyr = self.forces(x[0], x[1], delta, vx)
        return (fyf + fyr) / self.m


def simulate_truth(car, vx, t, delta):
    """RK4 do estado verdadeiro [vy, r] para a entrada delta(t) amostrada em t (passo fixo)."""
    dt = t[1] - t[0]
    x = np.zeros((len(t), 2))
    for k in range(len(t) - 1):
        d0, d1 = delta[k], delta[k + 1]; dm = 0.5 * (d0 + d1)
        k1 = car.deriv(x[k], d0, vx)
        k2 = car.deriv(x[k] + 0.5 * dt * k1, dm, vx)
        k3 = car.deriv(x[k] + 0.5 * dt * k2, dm, vx)
        k4 = car.deriv(x[k] + dt * k3, d1, vx)
        x[k + 1] = x[k] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def wrong_model(car, stiffness_err=0.15, mu_err=0.08, mass_err=0.03, iz_err=0.10):
    """Modelo interno imperfeito do filtro (erros de parâmetros típicos)."""
    return replace(car, B=car.B * (1 - stiffness_err), mu=car.mu * (1 - mu_err),
                   m=car.m * (1 + mass_err), Iz=car.Iz * (1 + iz_err))
