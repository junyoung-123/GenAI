"""Simulated time in an Isaac Sim demo, counted by physics steps, so each video frame shows the physics at its own time.
Rendering a frame (replicator step) also runs the timeline (one update, 1/60 s, measured): with two updates more a frame was 0.05 s of
physics for 1/30 s of video (played 1.5x fast), and anything moved once a frame (a hand, a foot) jumped and stood still. Pausing the
timeline while rendering took ~20 s a frame. So the physics runs up to the frame's time less what the render will add (measured at
every render), and moving things follow their path at every physics step (on_step).
    clk = sim_clock.Clock(app, tl, on_step=None)   # on_step(t, dt): called at every physics step, t from the first advance_to
    clk.advance_to(t)                              # physics up to t (s) less what rendering a frame adds
    clk.render(rt_subframes)                       # one frame rendered (the physics goes on by what it adds)"""
import omni.physx as _px, omni.replicator.core as rep

class Clock:
    def __init__(self, app, tl, on_step=None):
        self.app, self.tl, self.cb, self.t, self.t0, self.dr = app, tl, on_step, 0.0, None, None
        self.sub = _px.get_physx_interface().subscribe_physics_step_events(self._step)
    def _step(self, dt):
        self.t += dt
        if self.cb is not None and self.t0 is not None: self.cb(self.t - self.t0, dt)
    def now(self): return 0.0 if self.t0 is None else self.t - self.t0
    def advance_to(self, t):
        if self.t0 is None: self.t0 = self.t
        n = 0
        while self.now() < t - (self.dr or 0.0) - 1e-6 and n < 1000:
            self.app.update(); n += 1
    def render(self, rt_subframes):
        t_ = self.t; rep.orchestrator.step(rt_subframes=rt_subframes, pause_timeline=False); self.dr = self.t - t_
