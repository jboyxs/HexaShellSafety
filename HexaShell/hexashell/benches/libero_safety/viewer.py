"""Native MuJoCo window that follows an evaluation without controlling it."""

import multiprocessing as mp

import mujoco
import numpy as np

STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def check_display() -> None:
    import glfw

    error = "MuJoCo viewer needs a graphical session with OpenGL. Over SSH, enable X11 forwarding with GLX."
    # MuJoCo 3.3.7 waits for a handle even if GLFW fails in its background thread.
    if not glfw.init():
        raise RuntimeError(error)
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    try:
        window = glfw.create_window(1, 1, "MuJoCo display check", None, None)
    finally:
        glfw.default_window_hints()
    if not window:
        raise RuntimeError(error)
    glfw.destroy_window(window)


def run_window(model, shared, stop, ready) -> None:
    import mujoco.viewer

    with ready:
        try:
            check_display()
            data = mujoco.MjData(model)
            snapshot = np.frombuffer(shared.get_obj())
            with shared.get_lock():
                mujoco.mj_setState(model, data, snapshot[1:], STATE)
                version = snapshot[0]
            window = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
        except Exception as exc:
            ready.send(str(exc))
            return
        ready.send(None)
    with window:
        while window.is_running() and not stop.wait(1 / 60):
            with shared.get_lock():
                if snapshot[0] == version:
                    continue
                version = snapshot[0]
                state = snapshot[1:].copy()
            with window.lock():
                mujoco.mj_setState(model, data, state, STATE)
            window.sync(state_only=True)


class PassiveViewer:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        # Keep the GUI's OpenGL context and model edits separate from the simulator's EGL process.
        context = mp.get_context("spawn")
        self.model = model
        # The first slot is a revision counter, followed by the latest physics state.
        self.shared = context.Array("d", mujoco.mj_stateSize(model, STATE) + 1)
        self.snapshot = np.frombuffer(self.shared.get_obj())
        self.stop = context.Event()
        self.update(data)
        reply, ready = context.Pipe(duplex=False)
        self.process = context.Process(target=run_window, args=(model, self.shared, self.stop, ready), daemon=True)
        try:
            self.process.start()
            ready.close()
            if not reply.poll(30):
                raise RuntimeError("MuJoCo viewer did not open within 30 seconds")
            error = reply.recv()
            if error is not None:
                raise RuntimeError(error)
        except EOFError:
            self.close()
            raise RuntimeError("MuJoCo viewer exited during startup; see server.log") from None
        except BaseException:
            self.close()
            raise
        finally:
            reply.close()
            ready.close()

    def update(self, data: mujoco.MjData) -> None:
        with self.shared.get_lock():
            mujoco.mj_getState(self.model, data, self.snapshot[1:], STATE)
            self.snapshot[0] += 1

    def close(self) -> None:
        if self.process.pid is not None:
            self.stop.set()
            self.process.join(2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
