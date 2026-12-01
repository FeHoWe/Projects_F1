"""Modelo aerodinâmico simplificado de um carro de F1 com asas móveis.

Tudo é expresso em "área-coeficiente" (ClA e CdA, em m²), de modo que
    Downforce = 0.5 * rho * V² * ClA
    Arrasto   = 0.5 * rho * V² * CdA

Cada asa tem sustentação (negativa = downforce) linear com o ângulo do flap
até um ângulo de estol, depois perde eficiência. O arrasto = arrasto de forma
+ arrasto induzido proporcional a ClA².

O parâmetro de alto nível é o "nível aero" lam em [0, 1]:
    lam = 0  -> modo X (baixo arrasto, flaps quase fechados)
    lam = 1  -> modo Z (alto downforce, flaps abertos)

Os números são calibrados para dar ordens de grandeza realistas
(L/D ~ 2.5-3.5, ClA ~ 2-4 m²); NÃO representam nenhum carro real.
"""
from dataclasses import dataclass
import numpy as np

RHO = 1.225  # kg/m³ (ar ao nível do mar, 15 °C)


@dataclass
class WingModel:
    # ClA do corpo (assoalho/difusor), fixo
    cla_body: float = 1.20
    # Asa dianteira: ClA = c0 + c1*theta - c2*max(0, theta - theta_stall)²
    front_c0: float = 0.55
    front_c1: float = 0.030          # m² por grau
    front_theta_max: float = 15.0    # graus (curso do flap)
    front_stall: float = 13.0
    # Asa traseira
    rear_c0: float = 0.35
    rear_c1: float = 0.048
    rear_theta_max: float = 30.0
    rear_stall: float = 26.0
    stall_c2: float = 0.012
    # Arrasto: CdA = cda0 + k * ClA²
    cda0: float = 0.55
    k_induced: float = 0.10

    def _wing(self, c0, c1, stall, theta):
        return c0 + c1 * theta - self.stall_c2 * np.maximum(0.0, theta - stall) ** 2

    def angles(self, lam):
        """Ângulos dos flaps (graus) para um nível aero lam em [0, 1]."""
        lam = np.clip(lam, 0.0, 1.0)
        return self.front_theta_max * lam, self.rear_theta_max * lam

    def cla(self, lam=None, theta_front=None, theta_rear=None):
        if lam is not None:
            theta_front, theta_rear = self.angles(lam)
        f = self._wing(self.front_c0, self.front_c1, self.front_stall, theta_front)
        r = self._wing(self.rear_c0, self.rear_c1, self.rear_stall, theta_rear)
        return self.cla_body + f + r

    def cda(self, lam=None, theta_front=None, theta_rear=None):
        cla = self.cla(lam, theta_front, theta_rear)
        return self.cda0 + self.k_induced * cla ** 2

    def coefficients(self, lam=None, theta_front=None, theta_rear=None):
        return (self.cla(lam, theta_front, theta_rear),
                self.cda(lam, theta_front, theta_rear))

    @staticmethod
    def downforce(cla, v):
        return 0.5 * RHO * cla * np.asarray(v) ** 2

    @staticmethod
    def drag(cda, v):
        return 0.5 * RHO * cda * np.asarray(v) ** 2
