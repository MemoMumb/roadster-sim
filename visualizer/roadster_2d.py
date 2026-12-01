"""AE2220 v8: VIEWER ONLY. No force models, dynamics, integration, or grading.
Usage: from roadster_2d import animate2D; out = animate2D(t,x,z,theta)
N samples: t [s], COM x,z [m], continuous nose-up theta [rad].
dims=(L,H); com=(forward,down) from box geometric center to COM [m].
Default display supports are at (+/-0.38 L, H/2); these are NOT contact calculations.
Optional signals=[('Normal loads [N]', loads_Nx2, ['Front','Rear'])].
Optional obstacles: M x 3 [x_left,width,height] in world coordinates [m].
Defaults draw the whole scene. follow=True tracks the car. speed=1 is nominal real time.
Animation uses nearest supplied samples; plots use ALL samples. No interpolation,
unwrapping, collision detection, differentiation, or physical validation is performed.
Save: save='motion.html' (browser controls), '.gif' (Pillow), '.mp4' (FFmpeg).
Native plots can be saved using their toolbar or out['plots'][0].savefig('position.png').
Running this file alone shows prescribed kinematics, NOT a dynamics solution.
Requires NumPy and Matplotlib. Keep the returned out or the figure open.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from matplotlib.patches import Polygon, Rectangle


def animate2D(t, x, z, theta, *, dims=(4.5,1.2), com=(0,0),
              obstacles=None, signals=None, fps=30, speed=1, follow=False,
              title="Student trajectory (not a physics check)", save=None, show=True):
    """Display supplied planar motion; see module docstring for the data contract."""

    t, state = _inputs(t, np.column_stack([np.asarray(a).reshape(-1) for a in (x, z, theta)]))
    dims = np.asarray(dims, dtype=float); com = np.asarray(com, dtype=float)
    if dims.shape != (2,) or com.shape != (2,) or not np.isfinite(np.r_[dims, com]).all() or np.any(dims <= 0):
        raise ValueError("dims=(length,height)>0; com=(forward,down), in meters.")
    L, H = dims
    body = np.array([[-L/2,-H/2],[L/2,-H/2],[L/2,H/2],[-L/2,H/2]]) - com
    supports = np.array([[-.38*L,H/2],[.38*L,H/2]]) - com
    nose = np.array([[0,0],[L/2,0]]) - com
    extra = [] if signals is None else list(signals)
    plots = _plots(t, [("COM position [m]", state[:,:2], ["x","z"]),
                      ("Pitch [rad]", state[:,2], ["theta (as supplied)"])] + extra, title)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    body_artist = Polygon(body, closed=True, alpha=.35)
    ax.add_patch(body_artist)
    support_artist, = ax.plot([], [], "o", label="Display supports")
    nose_artist, = ax.plot([], [], "-", lw=3, label="Front direction")
    com_artist, = ax.plot([], [], "+", ms=9, label="COM")
    ax.plot(state[:,0], state[:,1], "--", lw=1, alpha=.5, label="Supplied COM path")
    ax.axhline(0, lw=1)
    bounds = [state[:,:2]]
    if obstacles is not None:
        obs = np.asarray(obstacles, dtype=float)
        if obs.ndim != 2 or obs.shape[1] != 3 or not np.isfinite(obs).all() or np.any(obs[:,1:] <= 0):
            raise ValueError("obstacles: M x 3 rows [x_left,width,height], with positive sizes.")
        for ox, ow, oh in obs:
            ax.add_patch(Rectangle((ox,0), ow, oh, alpha=.2))
            bounds.append(np.array([[ox,0],[ox+ow,oh]]))

    pts = np.vstack(bounds); pad = L
    ax.set_xlim(pts[:,0].min()-pad, pts[:,0].max()+pad)
    ax.set_ylim(min(0,pts[:,1].min())-pad/3, pts[:,1].max()+pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="World x [m]", ylabel="World z [m] (up)")
    ax.legend(loc="upper left", fontsize=8); ax.grid(True, alpha=.2)
    def draw(i):
        cx, cz, angle = state[i]
        c, s = np.cos(angle), np.sin(angle)
        A = np.array([[c,s],[s,-c]])  # Body forward/down -> world x/up.
        move = lambda v: v @ A.T + [cx,cz]
        body_artist.set_xy(move(body))
        for artist, points in [(support_artist,supports),(nose_artist,nose)]:
            p = move(points); artist.set_data(p[:,0],p[:,1])
        com_artist.set_data([cx],[cz])
        ax.set_title(f"{title}\nt = {t[i]:.3f} s | space: pause/resume")
        if follow:
            ax.set_xlim(cx-1.7*L,cx+1.7*L)
            ax.set_ylim(cz-L,cz+L)
        return body_artist, support_artist, nose_artist, com_artist
    ani = _play(fig, draw, t, fps, speed, save)
    out = {"figure":fig, "animation":ani, "plots":plots}
    if show:
        plt.show()
    return out

def _inputs(t, values):
    t = np.asarray(t, dtype=float).reshape(-1)
    a = np.asarray(values, dtype=float)
    if len(t) < 2 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError("t needs at least two finite, strictly increasing times [s].")
    if a.ndim != 2 or len(a) != len(t) or not np.isfinite(a).all():
        raise ValueError("Each history must have N finite rows, matching t.")
    return t, a


def _plots(t, items, title):
    """One figure per supplied quantity; never differentiate or infer forces."""
    figures = []
    for ylabel, data, labels in items:
        data = np.asarray(data, dtype=float)
        if data.ndim == 1:
            data = data[:, None]
        _inputs(t, data)
        if data.shape[1] != len(labels):
            raise ValueError("Provide one legend label per signal column.")
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        ax.plot(t, data)
        ax.set(xlabel="Time [s]", ylabel=ylabel, title=title)
        ax.legend(labels); ax.grid(True, alpha=0.25)
        figures.append(fig)
    return figures


def _play(fig, draw, t, fps, speed, save):
    """Nearest supplied pose, sampled on a uniform playback clock; not integration."""
    if not np.isfinite([fps, speed]).all() or fps <= 0 or speed <= 0:
        raise ValueError("fps and speed must be positive and finite.")
    count = int(np.ceil((t[-1] - t[0]) * fps / speed)) + 1
    if count > 20000:
        raise ValueError("Too many playback frames; increase speed or shorten the history.")
    clock = np.minimum(t[0] + np.arange(count) * speed / fps, t[-1])
    right = np.clip(np.searchsorted(t, clock), 1, len(t)-1)
    idx = np.where(clock-t[right-1] <= t[right]-clock, right-1, right)
    ani = FuncAnimation(fig, lambda k: draw(int(idx[k])), frames=count,
                        interval=1000/fps, blit=False, repeat=True,
                        cache_frame_data=False)
    paused = [False]
    def key(event):
        if event.key == " ":
            paused[0] = not paused[0]
            ani.pause() if paused[0] else ani.resume()
    fig.canvas.mpl_connect("key_press_event", key)
    fig._roadster_animation = ani  # Keep alive even if the caller ignores the return.
    draw(0)
    if save:
        path = Path(save)
        if path.suffix.lower() == ".html":
            with mpl.rc_context({"animation.embed_limit": 100}):
                content = ani.to_jshtml(fps=fps)
                content = re.sub(r'<link[^>]*>', '', content)  # No external icon font.
                icons = dict(play="▶", pause="Ⅱ", plus="+", minus="−",
                             **{"fast-backward":"|◀", "fast-forward":"▶|",
                                "step-backward":"‹", "step-forward":"›"})
                css = ".fa-flip-horizontal{display:inline-block;transform:scaleX(-1)}"
                css += "".join('.fa-'+k+':before{content:"'+v+'"}' for k,v in icons.items())
                path.write_text('<!doctype html><meta charset="utf-8"><title>Trajectory playback</title>'
                                +'<style>'+css+'</style>'+content, encoding="utf-8")
        elif path.suffix.lower() == ".gif":
            ani.save(str(path), writer=PillowWriter(fps=fps))
        elif path.suffix.lower() == ".mp4":
            ani.save(str(path), writer=FFMpegWriter(fps=fps))
        else:
            raise ValueError("save must end in .html, .gif, or .mp4 (MP4 needs FFmpeg).")
    return ani


if __name__ == "__main__":
    t = np.linspace(0,3,151)
    demo = animate2D(t, 2*t, .8+.05*np.sin(2*t), .08*np.sin(2*t),
                     title="KINEMATIC PREVIEW ONLY - not a simulation")
