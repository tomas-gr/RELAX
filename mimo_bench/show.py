"""Reproduce en MIMo los alcances de la etapa B de una corrida: video o visor interactivo.

Para cada objetivo y modelo, MIMo arranca en reposo y lleva el brazo, con el PID de
`MimoArm.reach`, a los ángulos que ese modelo infirió. El objetivo se muestra con la
pelota verde de la escena Reach (sin colisiones, solo marcador); como en Reach la
cabeza sigue a la pelota, MIMo mira el objetivo.

Ejemplos (desde la raíz de RELAX):

    python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --list
    python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --targets 0 2 4
    python -m mimo_bench.show --run runs/mimo_bench_v1/seed_0 --targets 0 --live

El video (MP4 H.264 con ffmpeg; si no hay ffmpeg, GIF) queda por defecto en
`<run>/videos/`.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SUCCESS_TOL = 0.02  # m, igual que el benchmark
CAMERA = (0.6, 110, -15)  # distancia (m), azimut y elevación (grados): vista lateral
GOOD, BAD, WHITE = (90, 200, 120), (240, 110, 80), (245, 245, 240)  # RGB
MAGENTA = (235, 40, 150)


def load_replays(run, models):
    """{modelo: npz} con los resultados de la etapa B guardados por el benchmark."""
    run = Path(run)
    available = {p.stem.removeprefix("stage_b_"): p for p in sorted(run.glob("stage_b_*.npz"))}
    if not available:
        raise SystemExit(f"No hay stage_b_*.npz en {run}; ¿es un directorio seed_<s>?")
    models = models or [m for m in available if m != "random"]
    missing = [m for m in models if m not in available]
    if missing:
        raise SystemExit(f"Sin resultados para {missing}. Disponibles: {sorted(available)}")
    return {m: dict(np.load(available[m])) for m in models}


def list_targets(replays, count=20):
    names = list(replays)
    print("objetivo | " + " | ".join(f"{n} (mm)" for n in names))
    for i in range(min(count, len(next(iter(replays.values()))["targets"]))):
        cells = [f"{1000 * replays[n]['kinematic_error'][i]:7.1f}" for n in names]
        print(f"{i:8d} | " + " | ".join(cells))
    print("Error cinemático: dónde queda la mano con los ángulos inferidos (≤ 20 mm = éxito).")


class Scene:
    """Arma la escena de MIMo con el objetivo como marcador y renderiza cuadros."""

    def __init__(self, width, height):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        from .arm import MimoArm
        self.mujoco = mujoco
        self.arm = MimoArm()
        m = self.model = self.arm.model
        self.data = self.arm.sim.data
        target = m.body("target").id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == target:
                # Pelota → marcador sin colisiones, de radio = tolerancia de éxito:
                # "punto de la mano dentro de la esfera" = alcance exitoso.
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
                m.geom_rgba[g] = [0.2, 0.85, 0.35, 0.35]
                m.geom_size[g][0] = SUCCESS_TOL
        joint = m.joint("target_joint").id
        self.ball_qpos, self.ball_dof = m.jnt_qposadr[joint], m.jnt_dofadr[joint]
        self.width, self.height = width, height
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance, self.camera.azimuth, self.camera.elevation = CAMERA

    def place_target(self, position):
        """Pone la pelota en `position` (marco del pecho) y la deja quieta."""
        d = self.data
        d.qpos[self.ball_qpos:self.ball_qpos + 3] = self.arm.frame_to_world(position)
        d.qvel[self.ball_dof:self.ball_dof + 6] = 0
        self.mujoco.mj_kinematics(self.model, d)

    def rest(self, target):
        self.arm.sim.set_state(self.arm.rest_qpos, np.zeros(self.model.nv))
        self.place_target(target)

    def hand_error(self, target):
        return float(np.linalg.norm(self.arm._effector_in_frame(self.data) - target))

    def render(self):
        if self.renderer is None:
            vis = self.model.vis.global_
            vis.offwidth, vis.offheight = max(vis.offwidth, self.width), max(vis.offheight, self.height)
            self.renderer = self.mujoco.Renderer(self.model, self.height, self.width)
        self.renderer.update_scene(self.data, self.camera)
        frame = self.renderer.render().copy()
        # camera[0] y [1] son los ojos estéreo (separados por vis.global_.ipd); la imagen
        # mono usa su promedio.
        cams = self.renderer.scene.camera
        return self._mark_hand(frame, self.mujoco.mjv_averageCamera(cams[0], cams[1]))

    def _mark_hand(self, frame, cam):
        """Dibuja encima de la imagen el punto que mide el benchmark: el origen de
        `right_hand`, a la altura de la muñeca. Queda dentro del antebrazo y la mano,
        así que se proyecta a 2D y se dibuja siempre visible."""
        import cv2
        pos, forward, up = np.array(cam.pos), np.array(cam.forward), np.array(cam.up)
        right = np.cross(forward, up)
        rel = self.data.body(self.arm.effector).xpos - pos
        depth = rel @ forward
        if depth <= 0:
            return frame
        h, w = frame.shape[:2]
        half_h = (cam.frustum_top - cam.frustum_bottom) / 2
        half_w = half_h * w / h
        u = (rel @ right * cam.frustum_near / depth - cam.frustum_center) / half_w
        v = (rel @ up * cam.frustum_near / depth - (cam.frustum_top + cam.frustum_bottom) / 2) / half_h
        point = (int(round((u + 1) / 2 * w)), int(round((1 - v) / 2 * h)))
        cv2.circle(frame, point, 8, WHITE, 2, cv2.LINE_AA)
        cv2.circle(frame, point, 5, MAGENTA, -1, cv2.LINE_AA)
        return frame

    def aim(self, target):
        """Cámara apuntando al punto medio entre hombro y objetivo."""
        shoulder = self.data.xpos[self.arm.origin_body]
        self.camera.lookat[:] = (shoulder + self.arm.frame_to_world(target)) / 2

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.arm.close()


def caption(frame, title, subtitle, color=WHITE):
    import cv2
    h, w = frame.shape[:2]
    band = frame.copy()
    cv2.rectangle(band, (0, 0), (w, 70), (20, 20, 20), -1)
    frame = cv2.addWeighted(band, 0.55, frame, 0.45, 0)
    cv2.putText(frame, title, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


def record(scene, replays, targets, fps, sim_speed):
    """Genera los cuadros: por objetivo, cada modelo (reposo → alcance → resultado)."""
    sim_dt = scene.arm.sim.dt
    every = max(1, round(sim_speed / (fps * sim_dt)))  # pasos de simulación por cuadro
    frames = []
    for t in targets:
        for name, r in replays.items():
            target, angles = r["targets"][t], r["angles"][t]
            title = f"{name}  |  objetivo {t}  (verde: objetivo +-20 mm, magenta: mano)"
            scene.rest(target)
            scene.aim(target)
            still = caption(scene.render(), title, "postura de reposo")
            frames += [still] * int(0.6 * fps)

            def on_step(step):
                scene.place_target(target)
                if step % every == 0:
                    frames.append(caption(scene.render(), title,
                                          f"alcanzando con el PID  t = {(step + 1) * sim_dt:.1f} s"))
            scene.arm.reach(angles, callback=on_step)
            error = scene.hand_error(target)
            kinematic = float(r["kinematic_error"][t])
            color = GOOD if error <= SUCCESS_TOL else BAD
            verdict = "alcanzado" if error <= SUCCESS_TOL else "fuera de tolerancia"
            # Ambos errores: si el cinemático es chico pero el físico grande, el modelo
            # acertó la postura y el PID no pudo llegar desde el reposo (no es culpa del modelo).
            final = caption(scene.render(), title,
                            f"error fisico {1000 * error:.1f} mm ({verdict})  |  "
                            f"postura del modelo, cinematico: {1000 * kinematic:.1f} mm", color)
            frames += [final] * int(2.0 * fps)
            print(f"objetivo {t:3d}  {name:10s}  error físico {1000 * error:6.1f} mm  "
                  f"cinemático {1000 * kinematic:6.1f} mm", flush=True)
    return frames


def write_video(frames, path, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if path.suffix == ".mp4" and ffmpeg:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for f in frames:
                proc.stdin.write(np.ascontiguousarray(f).tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg falló al codificar el video")
        return path
    import imageio.v2 as imageio  # sin ffmpeg: GIF (más pesado, pero se abre en todos lados)
    path = path.with_suffix(".gif")
    imageio.mimsave(path, [f[::2, ::2] for f in frames], duration=1000 / fps, loop=0)
    return path


def live(scene, replays, targets, speed):
    """Visor interactivo de MuJoCo (se puede rotar y hacer zoom con el mouse)."""
    import mujoco.viewer
    sim_dt = scene.arm.sim.dt
    with mujoco.viewer.launch_passive(scene.model, scene.data, show_left_ui=False,
                                      show_right_ui=False) as viewer:
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = CAMERA
        for t in targets:
            for name, r in replays.items():
                if not viewer.is_running():
                    return
                target, angles = r["targets"][t], r["angles"][t]
                print(f"objetivo {t}: {name} ...", end=" ", flush=True)
                scene.rest(target)
                viewer.cam.lookat[:] = (scene.data.xpos[scene.arm.origin_body]
                                        + scene.arm.frame_to_world(target)) / 2
                viewer.sync()
                time.sleep(1.0)

                def on_step(step):
                    scene.place_target(target)
                    viewer.sync()
                    time.sleep(sim_dt / speed)
                scene.arm.reach(angles, callback=on_step)
                print(f"error final {1000 * scene.hand_error(target):.1f} mm", flush=True)
                time.sleep(2.0)
        print("Fin. Cerrá la ventana para salir.")
        while viewer.is_running():
            time.sleep(0.1)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mimo_bench.show", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="directorio seed_<s> de una corrida")
    parser.add_argument("--models", nargs="+", help="por defecto: todos menos random")
    parser.add_argument("--targets", type=int, nargs="+", default=[0, 1, 2],
                        help="índices de objetivo (ver --list)")
    parser.add_argument("--list", action="store_true", help="tabla de errores por objetivo y salir")
    parser.add_argument("--live", action="store_true", help="visor interactivo en vez de video")
    parser.add_argument("--output", help="archivo de video (por defecto <run>/videos/...)")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="velocidad respecto del tiempo simulado (0.5 = cámara lenta)")
    args = parser.parse_args(argv)

    replays = load_replays(args.run, args.models)
    if args.list:
        list_targets(replays)
        return
    n = len(next(iter(replays.values()))["targets"])
    bad = [t for t in args.targets if not 0 <= t < n]
    if bad:
        sys.exit(f"Objetivos fuera de rango {bad}; hay {n} (0..{n - 1})")
    if args.live:
        os.environ["MUJOCO_GL"] = "glfw"
    scene = Scene(args.width, args.height)
    try:
        if args.live:
            live(scene, replays, args.targets, args.speed)
            return
        frames = record(scene, replays, args.targets, args.fps, args.speed)
        name = f"stage_b_{'-'.join(replays)}_t{'-'.join(map(str, args.targets))}.mp4"
        path = write_video(frames, args.output or Path(args.run) / "videos" / name, args.fps)
        print(f"Video: {path}  ({len(frames) / args.fps:.0f} s)")
    finally:
        scene.close()


if __name__ == "__main__":
    main()
