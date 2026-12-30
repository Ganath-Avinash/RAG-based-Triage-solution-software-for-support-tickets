// Plays the scenes: reveals one cue at a time, waits long enough to read, then moves on.
import { $, h, say, reduced } from "./util.js";
import { STAGES, renderScene, summary, stageOf } from "./scenes.js";

const CUE_MS = 850;

export class Player {
  constructor({ onEnd }) {
    this.onEnd = onEnd; this.i = -1; this.cue = 0; this.playing = false; this.trace = null;
    $("#rail").append(...STAGES.map((s, i) => h("li", {}, h("button", { type: "button", disabled: true, onclick: () => this.jump(i) }, h("span", { class: "dot", "aria-hidden": "true" }), s.short))),
      h("li", { class: "traveller", "aria-hidden": "true", role: "presentation" }));
    $("#back").onclick = () => this.jump(Math.max(0, this.i - 1));
    $("#next").onclick = () => (this.i < STAGES.length - 1 ? this.jump(this.i + 1) : this.finish());
    $("#finish").onclick = () => this.finish();
    $("#play").onclick = () => (this.playing ? this.pause() : this.play());
    this.idle();
  }

  get speed() { return Number($("#speed").value); }

  idle() {
    clearTimeout(this.timer); this.trace = null; this.i = -1; this.playing = false;
    $("#controls").hidden = true;
    $("#stage-title").textContent = "Six steps, one after another";
    $("#stage-body").replaceChildren(h("ol", { class: "preview" }, STAGES.map((s) => h("li", {}, h("strong", {}, s.title), h("span", {}, s.idle)))));
    this.rail();
  }

  load(trace) {
    this.trace = trace; $("#controls").hidden = false;
    // With reduced motion nothing plays by itself; each step appears complete.
    this.playing = !reduced();
    this.show(0);
  }

  show(i, whole = false) {
    clearTimeout(this.timer);
    this.i = i; this.cue = 0;
    const s = STAGES[i], scene = renderScene(s.key, this.trace);
    $("#stage-title").textContent = s.title;
    $("#stage-body").replaceChildren(scene);
    this.max = Math.max(0, ...[...scene.querySelectorAll(".cue")].map((e) => +e.dataset.cue));
    say(`Step ${i + 1} of ${STAGES.length}, ${s.title}. ${summary(s.key, this.trace)}`);
    this.rail(); this.buttons();
    if (whole || reduced() || !this.playing) this.reveal(this.max); else this.tick();
  }

  reveal(n) {
    this.cue = n;
    for (const e of $("#stage-body").querySelectorAll(".cue:not(.on)")) if (+e.dataset.cue <= n) {
      e.classList.add("on"); e.querySelector("canvas")?.dispatchEvent(new Event("reveal"));
    }
  }

  tick() {
    if (!this.playing) return;
    if (this.cue < this.max) {
      const key = STAGES[this.i].key;
      this.reveal(this.cue + 1);
      // The first cue of these scenes is itself an animation, so give it time.
      const slow = this.cue === 1 && (key === "normalize" || key === "retrieve") ? 2.6 : 1;
      this.timer = setTimeout(() => this.tick(), (CUE_MS * slow) / this.speed);
      return;
    }
    // Hold the finished scene long enough to read its two paragraphs.
    const n = [...$("#stage-body").querySelectorAll(".did, .why")].map((e) => e.textContent).join(" ").split(/\s+/).length;
    this.timer = setTimeout(() => this.advance(), Math.max(4500, n * 170) / this.speed);
  }

  advance() { this.i < STAGES.length - 1 ? this.show(this.i + 1) : this.finish(false); }
  jump(i) { this.show(i, false); }
  play() { this.playing = true; if (this.i === STAGES.length - 1 && this.done) { this.done = false; this.show(0); } else if (this.cue >= this.max) this.advance(); else { this.buttons(); this.tick(); } }
  pause() { this.playing = false; clearTimeout(this.timer); this.reveal(this.max); this.buttons(); }

  finish(byUser = true) {
    this.playing = false; this.done = true;
    if (this.i !== STAGES.length - 1) this.show(STAGES.length - 1, true); else { clearTimeout(this.timer); this.reveal(this.max); }
    this.buttons(); this.onEnd(this.trace, byUser);
  }

  buttons() {
    $("#back").disabled = this.i <= 0;
    $("#play").textContent = this.playing ? "Pause" : this.done && this.i === STAGES.length - 1 ? "Play again" : "Play";
    $("#finish").hidden = this.i === STAGES.length - 1;
    $("#next").textContent = this.i < STAGES.length - 1 ? "Next step" : "See the answer";
  }

  rail() {
    const rail = $("#rail"); rail.classList.toggle("live", !!this.trace); rail.style.setProperty("--at", Math.max(0, this.i));
    rail.querySelectorAll("button").forEach((b, i) => {
      b.disabled = !this.trace;
      b.toggleAttribute("aria-current", false);
      if (i === this.i) b.setAttribute("aria-current", "step");
      b.classList.toggle("past", i < this.i);
      b.classList.toggle("skipped", !!(this.trace && stageOf(this.trace, STAGES[i].key).skipped));
    });
  }
}
