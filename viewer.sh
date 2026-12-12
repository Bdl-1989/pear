#!/usr/bin/env bash
set -euo pipefail
work_dir=${WORK_DIR:-/home/teleop-rw8/Projects/pear-work}
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
viewer_dir=/tmp/pear-libero-model-demo
mesa_dir="$work_dir/envs/mesa"
export PYTHONPATH="$repo_dir"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$viewer_dir/cache"
export LIBERO_CONFIG_PATH="$work_dir/envs/libero/etc/libero"
export LD_LIBRARY_PATH="$mesa_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_dir/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_DRIVERS_PATH="$mesa_dir/lib/dri"
export __GLX_VENDOR_LIBRARY_NAME=mesa
export LIBGL_ALWAYS_SOFTWARE=1
export GALLIUM_DRIVER=llvmpipe
export XDG_RUNTIME_DIR="$viewer_dir/runtime"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=4
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
exec "$work_dir/envs/libero/bin/python" - "$@" <<'PYTHON'
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from examples.libero_trace.trace_server import EpisodeTrace, serve_trace
from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv


ENDPOINT = "http://127.0.0.1:18080/v1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT = """You control a Panda arm in a LIBERO simulation. Choose one command to make progress on the task.
You see the current gripper pose in the base frame and the labelled scene and wrist camera images.
Each translation moves the arm 4 cm. On the scene image, x_plus moves toward the bottom and y_plus toward the left.
z_plus lifts the arm and z_minus lowers it toward the table.
Align the open gripper above the target, descend, close, lift, move above the plate, descend and open.
Use the recent action results and the changed camera images to decide the next move.
Return one JSON object with a command from the available choices.
"""
COMMANDS = {
    "x_plus": ("arm", "x", 4.0),
    "x_minus": ("arm", "x", -4.0),
    "y_plus": ("arm", "y", 4.0),
    "y_minus": ("arm", "y", -4.0),
    "z_plus": ("arm", "z", 4.0),
    "z_minus": ("arm", "z", -4.0),
    "open": ("gripper", "width", 8.0),
    "close": ("gripper", "width", -8.0),
}
SCHEMA = {
    "type": "object",
    "properties": {"command": {"enum": list(COMMANDS)}},
    "required": ["command"],
    "additionalProperties": False,
}


def encode_frames(env, observation):
    frames = {}
    for camera, key in env.OBSERVATION_KEY_BY_CAMERA.items():
        frame = Image.fromarray(np.ascontiguousarray(observation[key][::-1, ::-1]))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=90)
        image = base64.b64encode(buffer.getvalue()).decode("ascii")
        frames[camera] = f"data:image/jpeg;base64,{image}"
    return frames


def next_action(env, observation, task, history, trace):
    state = MotionController.state(env.scene, observation)
    text = f"Task: {task}\nCurrent gripper pose: {json.dumps(state)}\nAvailable commands: {', '.join(COMMANDS)}\nRecent actions and measured results: {json.dumps(history[-4:])}"
    content = [{"type": "text", "text": text}]
    trace_content = content.copy()
    frames = encode_frames(env, observation)
    for camera, url in frames.items():
        label = {"type": "text", "text": f"[{camera}]"}
        content += [
            label,
            {"type": "image_url", "image_url": {"url": url}},
        ]
        trace_content += [label, {"type": "image_url", "image_url": {"url": f"camera:{camera}"}}]
    body = {
        "model": "qwen3_8_27b",
        "messages": [
            {"role": "system", "content": PROMPT + env.ENVIRONMENT_PROMPT},
            {"role": "user", "content": content},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"json": SCHEMA},
        "temperature": 0,
        "max_tokens": 224,
    }
    # Keep the exact images separately so the request is readable in the trace.
    trace_body = {
        **body,
        "messages": [body["messages"][0], {"role": "user", "content": trace_content}],
    }
    trace.start_step(trace_body, frames)
    request = urllib.request.Request(
        ENDPOINT + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with HTTP.open(request, timeout=180) as reply:
            response = json.load(reply)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    trace.update_step("Response received", response=response, latency_s=round(time.monotonic() - started, 2))
    choice = response["choices"][0]
    obj = json.loads(choice["message"]["content"])
    command = obj["command"]
    part, axis, amount = COMMANDS[command]
    action = {part: dict.fromkeys(axes, 0.0) for part, axes in MotionController.SCHEMA.items()}
    action[part][axis] = amount
    trace.update_step("Executing action", command=command, action=action)
    return command, action


def wait_for_server(viewer):
    deadline = time.monotonic() + 300
    while viewer.is_running() and time.monotonic() < deadline:
        try:
            with HTTP.open(ENDPOINT + "/models", timeout=2) as response:
                if any(model["id"] == "qwen3_8_27b" for model in json.load(response)["data"]):
                    return True
        except (OSError, ValueError):
            pass
        time.sleep(2)
    return False


def run():
    task_id = int(os.environ.get("PEAR_LIBERO_TASK_ID", "0"))
    max_turns = int(os.environ.get("PEAR_LIBERO_TURNS", "12"))
    env = LiberoEnv("libero_spatial", task_id, 0)
    try:
        import glfw
        import mujoco
        import mujoco.viewer

        observation = env._open_scene()
        task = str(env._benchmark().get_task(task_id).language)
        task = re.sub(r"\b(left|right)\b", lambda match: env.MIRRORED_SIDE_BY_SIDE[match[1]], task)
        print(f"LIBERO Spatial, task {task_id}, trial 0: {task}", flush=True)
        trace = EpisodeTrace({"task": task, "task_id": task_id, "model": "qwen3_8_27b"})
        sim = env.scene.sim
        model, data = sim.model._model, sim.data._data
        viewer_data = mujoco.MjData(model)
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model, spec))

        def copy_state():
            mujoco.mj_getState(model, data, state, spec)
            mujoco.mj_setState(model, viewer_data, state, spec)
            mujoco.mj_forward(model, viewer_data)

        copy_state()
        if not glfw.init():
            raise SystemExit("Could not connect to the desktop display.")
        port = int(os.environ.get("PEAR_TRACE_PORT", "8765"))
        with serve_trace(trace, port) as url, mujoco.viewer.launch_passive(
            model, viewer_data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            print(f"Episode trace: {url}", flush=True)
            print("MuJoCo viewer opened. Waiting for the local model server.", flush=True)
            if not wait_for_server(viewer):
                if not viewer.is_running():
                    return
                trace.set_status("Model server did not become ready")
                print("Model server did not become ready. Close the viewer to exit.", flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.1)
                return
            history = []
            remaining = env.MAX_STEP_N_BY_SUITE[env.suite]
            scene_step = env.scene.step

            def step_and_display(action):
                result = scene_step(action)
                if viewer.is_running():
                    with viewer.lock():
                        copy_state()
                    viewer.sync()
                    time.sleep(0.05)
                return result

            env.scene.step = step_and_display
            trace.set_status("Running")
            stop_reason = "Model action limit reached"
            try:
                for turn in range(1, max_turns + 1):
                    if not viewer.is_running():
                        return
                    command, action = next_action(env, observation, task, history, trace)
                    if not viewer.is_running():
                        return
                    print(f"Model action {turn}: {command} {json.dumps(action)}", flush=True)
                    with env._no_render():
                        observation, actions, rewards, done, outcome = MotionController(
                            env.scene, observation, action
                        ).move(remaining)
                    remaining -= len(actions)
                    pose = MotionController.state(env.scene, observation)
                    history.append({"action": action, "outcome": outcome, "pose": pose})
                    success = any(reward > 0 for reward in rewards)
                    observation = env.scene.env._get_observations(force_update=True)
                    trace.update_step(
                        "Complete", native_steps=len(actions), outcome=outcome, pose=pose,
                        rewards=rewards, success=success, remaining=remaining, after=encode_frames(env, observation),
                    )
                    print(f"Executed {len(actions)} simulator steps. Outcome: {outcome}. Task success: {success}.", flush=True)
                    if done or success:
                        stop_reason = "Task succeeded" if success else "Simulator step budget reached"
                        break
            except Exception as error:
                trace.fail(error)
                stop_reason = f"Episode error: {error}"
            trace.set_status(stop_reason)
            print(f"{stop_reason}. Close the viewer to exit.", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.1)
    finally:
        env._close_scene()


if __name__ == "__main__":
    run()
PYTHON
