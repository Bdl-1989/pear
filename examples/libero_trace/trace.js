const byId = (id) => document.getElementById(id);
const steps = byId("steps");
const follow = byId("follow");
const phase = byId("phase");
const cameras = byId("cameras");
const dialog = byId("image-dialog");
let selected = 0;
let displayedStep = null;
let renderedFrames = null;
let episodeSteps = [];
let requestVersion = 0;

function showCameras() {
  const frames = displayedStep?.[phase.value] ?? null;
  if (frames === renderedFrames) return;
  renderedFrames = frames;
  cameras.replaceChildren();
  cameras.hidden = !frames;
  byId("camera-empty").hidden = !!frames;
  byId("camera-empty").textContent = phase.value === "after"
    ? "No frames after the action yet"
    : "Waiting for camera frames";
  for (const [camera, source] of Object.entries(frames ?? {})) {
    const caption = camera === "agentview" ? "Scene camera" : "Wrist camera";
    const figure = document.createElement("figure");
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", `Expand ${caption.toLowerCase()}`);
    const image = new Image();
    image.src = source;
    image.alt = caption;
    button.append(image);
    button.addEventListener("click", () => {
      const expanded = byId("expanded");
      expanded.src = source;
      expanded.alt = caption;
      dialog.showModal();
    });
    const label = document.createElement("figcaption");
    label.textContent = caption;
    figure.append(button, label);
    cameras.append(figure);
  }
}

function showStep(step) {
  displayedStep = step;
  const format = (value) => JSON.stringify(value, null, 2);
  byId("input").textContent = format(step.request);
  byId("output").textContent = step.response
    ? format({ latency_s: step.latency_s, ...step.response })
    : step.error ?? step.status;
  byId("result").textContent = step.action ? format({
    command: step.command,
    action: step.action,
    native_steps: step.native_steps,
    outcome: step.outcome,
    pose: step.pose,
    rewards: step.rewards,
    task_success: step.success,
    simulator_steps_remaining: step.remaining,
    error: step.error,
  }) : step.error ?? "Waiting for an action";
  showCameras();
}

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function select(number) {
  selected = number;
  steps.value = number;
  byId("previous").disabled = number <= 1;
  byId("next").disabled = number >= episodeSteps.length;
  const summary = episodeSteps[number - 1];
  const version = ++requestVersion;
  if (displayedStep?.number === number && displayedStep.status === summary.status) return;
  const step = await get(`/api/steps/${number}`);
  if (version === requestVersion) showStep(step);
}

function reportConnectionError() {
  byId("status").textContent = "Trace disconnected";
}

function browse(number) {
  follow.checked = false;
  select(number).catch(reportConnectionError);
}

byId("previous").addEventListener("click", () => browse(selected - 1));
byId("next").addEventListener("click", () => browse(selected + 1));
steps.addEventListener("change", () => browse(Number(steps.value)));
phase.addEventListener("change", showCameras);
follow.addEventListener("change", () => {
  if (follow.checked && episodeSteps.length) select(episodeSteps.length).catch(reportConnectionError);
});

async function poll() {
  try {
    const episode = await get("/api/episode");
    byId("task").textContent = episode.task;
    byId("status").textContent = episode.status;
    const nativeSteps = episode.steps.reduce((count, step) => count + (step.native_steps ?? 0), 0);
    byId("metadata").textContent =
      `${episode.model} · Task ${episode.task_id} · ${episode.steps.length} model steps · ${nativeSteps} simulator steps`;
    if (JSON.stringify(episodeSteps) !== JSON.stringify(episode.steps)) {
      episodeSteps = episode.steps;
      if (episodeSteps.length) {
        steps.replaceChildren(...episodeSteps.map((step) =>
          new Option(`Step ${step.number} · ${step.command ?? step.status}`, step.number)));
        steps.disabled = false;
      }
    }
    if (episodeSteps.length) await select(follow.checked ? episodeSteps.length : selected || 1);
  } catch {
    reportConnectionError();
  } finally {
    window.setTimeout(poll, 1000);
  }
}

poll();
