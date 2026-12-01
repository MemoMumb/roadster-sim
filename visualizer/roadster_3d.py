"""AE2220 v8: 3D VIEWER ONLY. No dynamics, contacts, or numerical solver.
Usage: out = animate3D(t, position, attitude)
position: N x 3 COM world coordinates [x,y,z] in meters.
attitude: N x 3 [roll,pitch,yaw] continuous radians, unless attitude_type='matrix'.
Matrix mode: N x 3 x 3 matrices R, with v_world=R@v_body (no quaternion input).
World axes: forward/port/up; body axes: forward/starboard/down.
Euler convention: R=diag(1,-1,-1) @ Rz(yaw) @ Ry(pitch) @ Rx(roll).
Zero angles are an upright car; positive pitch lifts nose, positive roll lowers
starboard, positive yaw turns starboard. All three matrix columns are body axes
in world coordinates. Student simulation conventions must be converted if different.
Body geometry: dims=(L,W,H), com=(forward,starboard,down) from box center to COM.
obstacles: M x 6 rows [xmin,ymin,zmin,length,width,height], meters; drawing only.
track: optional M x 3 polyline for a custom scene (e.g. a bonus ramp).
signals=[('Loads [N]', loads_Nx4, ['FL','FR','RL','RR'])] plots only supplied data.
All history samples are plotted. Animation selects nearest samples on its clock;
no automatic angle unwrapping or rotation interpolation. Supply dense trajectories.
save='motion.html' or '.gif'; '.mp4' requires FFmpeg. Space toggles native playback.
Running this file alone shows labeled prescribed motion, NOT a roll solution.
Requires NumPy and Matplotlib; no SciPy, STL file, or external course module.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def euler_to_matrix(euler):
    """Render 3-2-1 angles; does NOT integrate angles or invert angle rates."""
    a = np.asarray(euler,dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("Euler history must be finite N x 3 [roll,pitch,yaw].")
    matrices = []
    for r,p,y in a:
        cr,sr,cp,sp,cy,sy = np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
        rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
        ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
        rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
        matrices.append(np.diag([1,-1,-1]) @ rz @ ry @ rx)
    return np.asarray(matrices)


def animate3D(t, position, attitude, *, attitude_type="euler", dims=(4.5,2,1.2),
              com=(0,0,0), obstacles=None, track=None, signals=None, fps=30,
              speed=1, follow=False, title="Student 3D trajectory", save=None, show=True):
    """Display your trajectory; use module docstring for exact conventions."""
    t, pos = _inputs(t,position)
    if pos.shape[1] != 3:
        raise ValueError("position must be N x 3 [x,y,z].")
    a = np.asarray(attitude,dtype=float)
    plot_items = [("COM position [m]",pos,["x","y","z"])]
    if attitude_type == "euler":
        if a.shape != (len(t),3):
            raise ValueError("Euler attitude must be N x 3 [roll,pitch,yaw].")
        R = euler_to_matrix(a)
        plot_items.append(("Euler angles [rad] (as supplied)",a,["roll","pitch","yaw"]))
    elif attitude_type == "matrix":
        R = a
        if R.shape != (len(t),3,3) or not np.isfinite(R).all():
            raise ValueError("Matrix history must be finite N x 3 x 3, body-to-world.")
        if np.max(np.abs(R.transpose(0,2,1) @ R-np.eye(3))) > 1e-4 or np.max(np.abs(np.linalg.det(R)-1)) > 1e-4:
            raise ValueError("R must be proper orthonormal; fix rotation drift in YOUR simulation.")
    else:
        raise ValueError("attitude_type must be 'euler' or 'matrix'.")
    dims, com = np.asarray(dims,dtype=float),np.asarray(com,dtype=float)
    if dims.shape != (3,) or com.shape != (3,) or not np.isfinite(np.r_[dims,com]).all() or np.any(dims <= 0):
        raise ValueError("dims=(L,W,H)>0; com=(forward,starboard,down), meters.")
    unit = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                     [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])/2
    body = unit*dims-com
    faces = np.array([[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]])
    marks = np.array([[0,0,0],[dims[0]/2,0,0],[0,dims[1]/2,0],[0,0,dims[2]/2]])
    plots = _plots(t,plot_items+([] if signals is None else list(signals)),title)
    fig = plt.figure(figsize=(9,7),layout="constrained"); ax = fig.add_subplot(projection="3d")
    shell = Poly3DCollection([],alpha=.25,linewidths=.7); ax.add_collection3d(shell)
    axes_art = [ax.plot([],[],[],lw=2,label=label)[0] for label in ("a1 front","a2 starboard","a3 down")]
    ax.plot(pos[:,0],pos[:,1],pos[:,2],"--",lw=1,alpha=.5,label="Supplied COM path")
    points = [pos]
    if track is not None:
        tr = np.asarray(track,dtype=float)
        if tr.ndim != 2 or tr.shape[1] != 3 or len(tr)<2 or not np.isfinite(tr).all():
            raise ValueError("track must be a finite M x 3 polyline, M>=2.")
        ax.plot(tr[:,0],tr[:,1],tr[:,2],lw=2,label="Scene track (drawing only)"); points.append(tr)
    if obstacles is not None:
        obs = np.asarray(obstacles,dtype=float)
        if obs.ndim != 2 or obs.shape[1] != 6 or not np.isfinite(obs).all() or np.any(obs[:,3:]<=0):
            raise ValueError("obstacles need M x 6 [xmin,ymin,zmin,L,W,H], positive sizes.")
        for o in obs:
            v = (unit+.5)*o[3:]+o[:3]; points.append(v)
            ax.add_collection3d(Poly3DCollection(v[faces],alpha=.2))
    pts = np.vstack(points); pad = max(dims)
    lo,hi = pts.min(axis=0)-pad,pts.max(axis=0)+pad
    lo[2] = min(lo[2],-.5)
    ground = [[lo[0],lo[1],0],[hi[0],lo[1],0],[hi[0],hi[1],0],[lo[0],hi[1],0]]
    ax.add_collection3d(Poly3DCollection([ground],alpha=.08))
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
           xlabel="World x [m]",ylabel="World y [m] (port)",zlabel="World z [m] (up)")
    ax.set_box_aspect(hi-lo); ax.view_init(elev=22,azim=-60); ax.legend(fontsize=8)
    def draw(i):
        vertices = body @ R[i].T+pos[i]; shell.set_verts(vertices[faces])
        tips = marks @ R[i].T+pos[i]
        for k,line in enumerate(axes_art):
            v = tips[[0,k+1]]; line.set_data_3d(v[:,0],v[:,1],v[:,2])
        ax.set_title(f"{title}\nt = {t[i]:.3f} s | space: pause/resume")
        if follow:
            ax.set_xlim(pos[i,0]-pad*1.3,pos[i,0]+pad*1.3)
            ax.set_ylim(pos[i,1]-pad*1.3,pos[i,1]+pad*1.3)
            ax.set_zlim(pos[i,2]-pad*1.3,pos[i,2]+pad*1.3)
            ax.set_box_aspect([1,1,1])
        return [shell]+axes_art
    ani = _play(fig,draw,t,fps,speed,save)
    out = {"figure":fig,"animation":ani,"plots":plots}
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
    pos = np.column_stack([2*t,np.zeros_like(t),1.5+0*t])
    angles = np.column_stack([.6*np.sin(2*t),0*t,0*t])
    demo = animate3D(t,pos,angles,title="KINEMATIC PREVIEW ONLY - not a simulation")
