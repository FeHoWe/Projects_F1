"""Analisa QUALQUER vídeo onboard (sem verdade de campo): imprime/plota velocidade, guinada e horizonte.

    python analyze_video.py meu_video.mp4 --f 900 --h 0.9

--f : distância focal em pixels (calibre com um tabuleiro de xadrez no OpenCV)
--h : altura da câmera acima do solo [m]
A escala de velocidade depende de f e h: sem calibração, interprete só tendências (aceleração/frenagem).
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision import Camera, analyze, smooth, read_video

ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("--f", type=float, required=True)
ap.add_argument("--h", type=float, required=True); ap.add_argument("--csv", default="resultado.csv"); args = ap.parse_args()
frames, fps = read_video(args.video)
H, W = frames[0].shape[:2]
o = analyze(frames, fps, Camera(f=args.f, h=args.h, cx=W / 2, cy=H / 2))
t = np.arange(len(o["speed"])) / fps
data = np.column_stack([t, smooth(o["speed"]), smooth(o["yaw_rate"]), o["horizon"], o["n_ground"], o["n_far"]])
np.savetxt(args.csv, data, delimiter=",", header="t_s,velocidade_ms,guinada_rad_s,horizonte_px,pts_solo,pts_distantes", comments="")
print(f"{len(t)} quadros analisados -> {args.csv}")
