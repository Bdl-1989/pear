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
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from examples.libero_trace.trace_server import EpisodeTrace, serve_trace
from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs import __file__ as envs_package
from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv


ENDPOINT = "http://127.0.0.1:18080/v1"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPT_TEMPLATE = Path(envs_package).with_name("system_prompt.md").read_text()
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."
# The current system prompt, state and two 512 px frames fit in this allowance.
CURRENT_INPUT_TOKENS = 2048
# An earlier state and two frames take about 600 tokens before reasoning.
HISTORY_INPUT_TOKENS = 1024
ACTION_TOKEN_DEFAULTS = {"xhigh": 8192, "medium": 4096, "low": 2048, "off": 512}


def encode_frames(env, observation):
    frames = {}
    for camera, key in env.OBSERVATION_KEY_BY_CAMERA.items():
        frame = Image.fromarray(np.ascontiguousarray(observation[key][::-1, ::-1]))
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=90)
        image = base64.b64encode(buffer.getvalue()).decode("ascii")
        frames[camera] = f"data:image/jpeg;base64,{image}"
    return frames


def next_action(env, observation, system_prompt, history, trace, effort, max_tokens, context_length):
    state = MotionController.state(env.scene, observation)
    text = JsonBlockProtocol.turn_text(state, REMINDER)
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
    # Keep complete, recent observation/action pairs within the model's context.
    remaining_context = context_length - max_tokens - CURRENT_INPUT_TOKENS
    recent = []
    for turn in reversed(history):
        cost = turn["tokens"] + HISTORY_INPUT_TOKENS
        if cost > remaining_context:
            break
        remaining_context -= cost
        recent.append(turn)
    recent.reverse()
    system = {"role": "system", "content": system_prompt}
    user = {"role": "user", "content": content}
    template = {"enable_thinking": effort != "off", "preserve_thinking": True}
    if effort != "off":
        template["reasoning_effort"] = effort
    body = {
        "model": "qwen3_8_27b",
        "messages": [
            system,
            *(message for turn in recent for message in (turn["user"], turn["assistant"])),
            user,
        ],
        "chat_template_kwargs": template,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": -1,
        "max_tokens": max_tokens,
    }
    # Earlier images are available on the corresponding step of the trace.
    trace_body = {
        **body,
        "messages": [
            system,
            *(message for turn in recent for message in (turn["trace_user"], turn["assistant"])),
            {"role": "user", "content": trace_content},
        ],
    }
    number = trace.start_step(trace_body, frames)
    request = urllib.request.Request(
        ENDPOINT + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with HTTP.open(request, timeout=900) as reply:
            response = json.load(reply)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    trace.update_step("Response received", response=response, latency_s=round(time.monotonic() - started, 2))
    choice = response["choices"][0]
    message = choice["message"]
    inline_reasoning, separator, answer = (message["content"] or "").rpartition("</think>")
    blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer)
    if not blocks:
        raise ValueError(f"Model response has no fenced JSON action (finish reason: {choice['finish_reason']})")
    action = json.loads(blocks[-1])
    JsonBlockProtocol.check_action(action, MotionController.SCHEMA)
    assistant = {"role": "assistant", "content": answer.strip()}
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if not reasoning and separator:
        reasoning = inline_reasoning.removeprefix("<think>").strip()
    if reasoning:
        assistant["reasoning"] = reasoning
    history.append({
        "user": user,
        "trace_user": {"role": "user", "content": [
            block if block["type"] != "image_url" else {
                "type": "image_url", "image_url": {"url": f"step:{number}/{block['image_url']['url']}"}
            }
            for block in trace_content
        ]},
        "assistant": assistant,
        "tokens": response["usage"]["completion_tokens"],
    })
    trace.update_step("Executing action", action=action)
    return action


def wait_for_server(viewer):
    deadline = time.monotonic() + 300
    while viewer.is_running() and time.monotonic() < deadline:
        try:
            with HTTP.open(ENDPOINT + "/models", timeout=2) as response:
                for model in json.load(response)["data"]:
                    if model["id"] == "qwen3_8_27b":
                        return model
        except (OSError, ValueError):
            pass
        time.sleep(2)
    return None


def run():
    task_id = int(os.environ.get("PEAR_LIBERO_TASK_ID", "0"))
    max_turns = int(os.environ.get("PEAR_LIBERO_TURNS", "30"))
    effort = os.environ.get("PEAR_REASONING_EFFORT", "off")
    if effort not in ACTION_TOKEN_DEFAULTS:
        raise SystemExit("PEAR_REASONING_EFFORT must be xhigh, medium, low, or off")
    max_tokens = int(os.environ.get("PEAR_MAX_ACTION_TOKENS", str(ACTION_TOKEN_DEFAULTS[effort])))
    history = deque(maxlen=int(os.environ.get("PEAR_HISTORY_TURNS", "4")))
    if max_tokens <= 0:
        raise SystemExit("PEAR_MAX_ACTION_TOKENS must be positive")
    env = LiberoEnv("libero_spatial", task_id, 0)
    try:
        import glfw
        import mujoco
        import mujoco.viewer

        observation = env._open_scene()
        task = str(env._benchmark().get_task(task_id).language)
        task = re.sub(r"\b(left|right)\b", lambda match: env.MIRRORED_SIDE_BY_SIDE[match[1]], task)
        system_prompt = JsonBlockProtocol.system_prompt(PROMPT_TEMPLATE, env.ENVIRONMENT_PROMPT, task)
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
            server_model = wait_for_server(viewer)
            if server_model is None:
                if not viewer.is_running():
                    return
                trace.set_status("Model server did not become ready")
                print("Model server did not become ready. Close the viewer to exit.", flush=True)
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.1)
                return
            context_length = server_model["max_model_len"]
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
                if max_tokens + CURRENT_INPUT_TOKENS > context_length:
                    raise ValueError(
                        f"Server context is {context_length} tokens. Restart server.sh with a larger "
                        "PEAR_MAX_MODEL_LEN or lower PEAR_MAX_ACTION_TOKENS."
                    )
                print(f"Reasoning: {effort}, {max_tokens} output tokens per move, "
                      f"{context_length} context tokens, up to {history.maxlen} prior turns.", flush=True)
                for turn in range(1, max_turns + 1):
                    if not viewer.is_running():
                        return
                    action = next_action(env, observation, system_prompt, history, trace, effort, max_tokens, context_length)
                    if not viewer.is_running():
                        return
                    print(f"Model action {turn}: {json.dumps(action)}", flush=True)
                    with env._no_render():
                        observation, actions, rewards, done, outcome = MotionController(
                            env.scene, observation, action
                        ).move(remaining)
                    remaining -= len(actions)
                    pose = MotionController.state(env.scene, observation)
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
