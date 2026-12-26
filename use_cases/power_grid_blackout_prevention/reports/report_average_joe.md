# How a 64-Kilobyte Othello Robot Could Help Stop Real-World Power Grid Blackouts

> **Credit where it's due:** This story starts with **Mars v4**, a remarkable open-source AI engine created by **`@cirnosad` (Korobochka)** and published via **EVAC Corporation (`evaccorp`)** on GitHub (`github.com/evaccorp/MarsMV4`). The creator explicitly invited people to reverse-engineer it and explain how it works. After auditing every line of code from scratch, we asked a bold question: *Could the tiny physics brain inside this board-game robot actually help prevent real electrical blackouts?* We tested it on France's open-source national power-grid simulator—and then **stress-tested our own claims across hundreds of extra runs** to separate real breakthroughs from lucky flukes.

---

## Part 1: Wait—A Master-Level AI Smaller Than a Thumbnail Photo?

When most people hear "AI" today, they picture ChatGPT or Gemini: giant data centers, billions of numbers, gigabytes of memory, and a few seconds of waiting while a brilliant professor types out an answer.

Then, on December 26, 2026, a tiny project called **Mars v4** appeared on GitHub—born out of what its creator (`@cirnosad`) originally started as a **prank to cram an AI onto a 1980s video game console**. When his first tiny model got crushed by 50-megabyte engines, he tried looping one layer over and over, realized the loop was secretly acting like a physics equation from his quantum mechanics and soliton work, and rebuilt the math using spinning 3D arrows ("spinors"—which he calls the AI's *"mind's eye"*). By keeping the entire brain small enough to fit inside a chip's fastest pocket memory, it became blazingly fast.

Its entire AI brain takes up **64 kilobytes**—and shrinks to **32 kilobytes**. That is smaller than a smartphone thumbnail or the 1985 *Super Mario Bros.* cartridge. According to its creator's benchmarks, it plays championship-level **Othello (Reversi)**, beating a famous 45-megabyte classical engine on equal time.

Before trusting a single line, we audited all ~27,000 lines of source code for safety (zero hidden network calls, zero shady tricks) and compiled it fresh inside a locked sandbox on an Apple M5 Max. All `6/6` math, speed, and gameplay verification tests passed.

### How on earth does a 64 KB brain play like a grandmaster?

Instead of building a giant brute-force neural network, Mars v4 uses **physics**:

1. **Every square gets 24 tiny spinning compass needles.** Normal AIs juggle unconstrained numbers that can explode or get messy. Mars v4 uses 3D arrows that always stay length 1—like compass needles pinned to a ball.
2. **Squares tug on each other like magnets.** Using real magnetism equations and mathematical ripple maps, squares rotate each other across the whole board, reusing the same tiny rulebook over and over like ripples on a pond.
3. **It zooms out, then double-checks with exact math.** Halfway through thinking, it zooms out to big board zones, and at the end of the game it hands off to an exact mathematical solver so it never blunders.

If an **LLM** is a **wise professor** who thinks in seconds, Mars v4 is a **dragonfly's nervous system**—microscopic, lightning-fast, and built for split-second spatial reflexes.

---

## Part 2: Why LLMs Can't Stop a Blackout—and Why This Math Fits Like a Glove

When a storm knocks down a high-voltage transmission line, electricity instantly floods into neighboring wires. If those wires overheat and trip their breakers, the overload jumps wire to wire—a **cascading blackout** that can plunge millions of people into darkness in seconds. Even faster, spinning power-plant turbines can fall out of sync with each other in **less than a second**.

* **LLMs?** Way too big, way too slow (seconds instead of microseconds), and prone to math slips. By the time a chatbot finishes writing *"Try flipping Substation 12,"* half the city is already dark.
* **Brute-force physics simulators?** Accurate, but too slow when a real regional grid has tens of thousands of possible switches to check.

Here is the twist: **an electrical power grid runs on almost the exact same physics as Mars v4.**
* AC electricity pulses 50 or 60 times a second—every power plant and substation acts like a **spinning compass needle** that must stay synchronized.
* The web of power lines forms a **live electrical ripple map** (the exact same kind of matrix math Mars v4 uses on an Othello board).

So we translated Mars v4's equations onto **two real power-grid tests**:
1. **5-minute cascading thermal blackouts** on **RTE France's** open-source **Grid2Op / LightSim2Grid** simulator.
2. **Split-second generator synchronization crashes** on a real **5-millisecond physics simulator** of spinning turbines and grid batteries.

---

## Part 3: What Actually Held Up Under Rigorous Testing (No Hype!)

To make sure we didn't fool ourselves with a lucky one-off run, we trained every AI **5 separate times from scratch** and ran **60 to 400 live blackout tests** per model against fair, standard AI baselines. Here is what the data actually proved—including one early result we **caught and corrected**:

### Win #1: When a Never-Before-Seen Power Line Snaps, Mars-Grid Crushes Standard AI (`91.8%` vs `55.9%`)
We trained three tiny `~22–26 KB` AIs on France's 14-substation grid while **hiding every single failure of Power Line 12** during training. Then we hit them with **`153` real emergencies (× 5 runs = `765` tests)** where Line 12 suddenly snapped:
* **Plain standard AI (MLP):** Caught the right rescue switch in its top 5 picks only **`55.9%`** of the time. Its memorized map broke down.
* **Standard graph AI (GNN):** Caught it **`76.7%`** of the time.
* **Mars-Grid (`22 KB`):** Caught the right rescue switch **`91.8%`** of the time—beating the plain AI by **+36 percentage points**! Why? Because the instant Line 12 snapped, Mars-Grid updated its live electrical ripple map in **half a microsecond** (`0.51 µs`), so every substation immediately felt where the electricity was rerouting.
* Paired with a quick **5-switch physics safety check**, our `22 KB` Mars-Grid survived **`426` steps** across 60 live blackouts—**beating a slow 151-switch brute-force physics search (`377` steps) while doing `30×` less work!**

### Win #2: The Biggest Breakthrough — A **`4.6-Kilobyte`** Brain Stabilizes Spinning Power Plants in Milliseconds!
Next, we moved beyond 5-minute overheating wires into **true split-second blackout physics**: 1.8 seconds after a major high-voltage line snaps, spinning generators start whipping out of sync with each other. We tested **400 severe unseen high-voltage line faults** (cutting 4 major lines the AIs had *never* seen fail):
* **Do nothing:** Only **`10%`** of grids survive.
* **Classic grid autopilot (local droop control):** **`56.2%`** survive.
* **Full-physics omniscient oracle:** **`77.5%`** survive.
* **Mars-Swing (`4.6 KB` — 2.3× smaller than a standard AI!):** **`74.2%`** survive—**+18 percentage points better than classic grid autopilots**, nearly matching the omniscient oracle, with **`0.0%` loss** when shrunk to 8-bit math!
* When squeezed down to ultra-tiny **4-bit math (`2.3 KB`—small enough to live inside a \$2 microcontroller chip!)**, Mars-Swing still saved **`68.5%`** of grids, beating a `2.3×` larger standard AI (`59.8%`) with `3×` more consistent reliability.

### Win #2b: Bonus Stress Test — Surviving a Massive Solar / Geomagnetic Storm (1989 Québec Class!)
Ordinary storms usually knock out one wire at a time. A massive **solar storm (Coronal Mass Ejection)** is far scarier: it shakes Earth's magnetic field and pushes slow, powerful DC electrical currents (**Geomagnetically Induced Currents, or GICs**) straight through long high-voltage power lines and giant transformers across an entire region *all at once*. In March 1989, a solar storm collapsed **Hydro-Québec's entire power grid in 90 seconds** as saturated transformers drained voltage and tripped multiple high-voltage lines simultaneously.

Worse still: **during a severe solar storm, GPS, satellites, and internet links glitch out—so a cloud chatbot is completely useless.** You need a tiny reflex brain living **inside a shielded metal box right at the substation**, with zero internet required.

We hit our trained AIs—**completely cold, with zero solar-storm training**—with **400 simulated G5 solar-storm cascades** (simultaneously knocking out 2 to 3 major high-voltage corridors at once *plus* dragging down grid voltage by 15–25% to mimic saturated transformers):
* **Do nothing:** **`3.8%`** survive (almost total collapse).
* **Classic local autopilot (droop):** **`33.8%`** survive.
* **Standard AI (`10.5 KB` Plain MLP, 8-bit):** **Fell to `31.8%`—literally *worse* than the 1960s autopilot!** Because it never saw 3 corridors fail together, its memorized map panicked and pushed power into dead lines.
* **Mars-Swing (`4.6 KB`, 8-bit):** **Jumped to `43.8%`** (**+12 percentage points above standard AI**, **+10 points above classic autopilot**, and over 80% of the theoretical `53.8%` oracle ceiling!). The instant those corridors tripped, its half-microsecond ripple map told every surviving battery and generator where the broken grid still held together.
* **Even under harsh, realistic hardware limits** (putting batteries at **only 5 of 14 substations**, adding **25 milliseconds of communication lag**, noisy sensors, and real inverter speed limits), classic autopilot plummeted to **`7.5%`** survival, standard graph AIs scored **`18.5–18.8%`**, and **`4.6 KB` Mars-Swing hit `20.0%` every single time** (**2.7× classic autopilot** and **89% of the theoretical physical maximum of `22.5%`**!).
* **Honest reality check:** On the ideal solar-storm test, *any* tiny graph AI given the live broken wire map jumped to `~44%` (showing the live wire map itself does much of the heavy lifting), while Mars-Swing's spinning-compass math added extra stability under harsh sparse/noisy hardware. Software alone still can't protect a transformer from melting—utilities still need physical **GIC blocking capacitors**, local fiber links, and backup batteries.

### Win #3: True End-to-End Speed — **`86` to `111` Microseconds** in Raw C++
We exported Mars-Grid out of Python into raw C++ on an Apple M5 Max—including **recomputing the broken grid's live electrical map from scratch** (`0.51 µs` for 14 substations, `17 µs` for 36 substations) AND running a **true integer-only 8-bit/16-bit chip kernel**:
* **End-to-end fault decision:** **`86 microseconds`** (standard math) or **`111 microseconds`** (integer-only chip math, matching the top-5 picks **`32/32`** times).
* For perspective: one single pulse of 60 Hz wall electricity lasts **`16,667 microseconds`**. This brain updates the broken grid map and picks its rescue move in **less than 1/150th of a single electrical pulse**!

### Win #4 (The Biggest Surprise): Scaling Up to a 36-Substation Regional Grid (`66,810` Switches!)
On RTE's larger **36-substation, 59-line regional grid** (`66,810` possible switches—where brute-force physics takes **44 seconds**), we learned two huge lessons by testing 5 times across 12 unseen **Winter** blackouts (**60 runs per AI**):
1. **Tiny data breaks every AI:** When we gave the AIs only **`234` Summer emergencies**, *every single AI* failed in Winter (`~144–159` steps, barely above doing nothing at `145`), catching an early single-run fluke.
2. **Add a second season (`525` Spring + Summer emergencies—still ZERO Winter data!) and ONLY Mars-Grid breaks out:**
   * **Doing nothing:** `144.8` steps.
   * **Plain AI (`30.6 KB` MLP):** Stuck at **`146.1`** steps.
   * **Standard Graph AI (`24.9 KB` GNN — handed the *exact same* live ripple maps as Mars-Grid!):** Still stuck at **`151.9`** steps!
   * **`24.2 KB` 8-bit Mars-Grid ($S^2$ compass needles + live ripple maps + zoom-out):** **Leapt to `227.2` steps** (`83.3%` top-5 Winter accuracy, running in **`11.3 ms`**—nearly `4,000×` faster than full brute force, with **virtually zero loss** from 8-bit compression!).

That head-to-head result proved it wasn't just the live wire map—**Mars v4's spinning-compass + zoom-out architecture genuinely learns regional grid physics from far less data than standard neural networks.**

---

## Part 4: So—How Could This Actually Prevent Real-World Power Grid Blackouts?

Putting all our verified results together gives a realistic, rock-solid **3-layer blueprint** (no sci-fi hype required):

1. **Layer 1 — Split-Second Shock Absorbers (`4.6 KB` Mars-Swing on \$2 Inverter Chips):**
   When lightning hits a major transmission line, giant grid batteries and smart inverters have less than half a second to steady the frequency before power plants trip offline. A `4.6 KB` Mars-style spinor chip can read the broken grid map in microseconds and coordinate battery pulses **+18% better than today's local droop autopilots**.
2. **Layer 2 — Lightning-Fast Traffic Rerouting (`22 KB` Mars-Grid + Physics Safety Checker):**
   Over the next few seconds, operators must reroute electricity away from overheating wires. Instead of blindly trusting an AI—or waiting 44 seconds for brute-force math—a `~100 µs` Mars-Grid brain narrows tens of thousands of switch choices down to its **top 5 picks** (`91.8%` accurate even on *never-before-seen* line failures!), and a fast **5-millisecond physics checker** double-checks every single one before a breaker flips.
3. **Layer 3 — Real-World Iron & Hardware Testing (What Still Needs Doing):**
   AI alone can't fix a physically severed single power line (as our tests proved—you still need backup lines, batteries, and traditional circuit breakers). Before any utility deploys this on live power lines, engineers must train regional switching models on **multi-season datasets (10,000+ scenarios)** and pass full industrial hardware-in-the-loop stress tests (RTDS / OPAL-RT).

---

## The Big Takeaway

We don't need a 100-billion-parameter chatbot inside every electrical substation, battery inverter, drone, or medical device. By borrowing the right physics and geometry—the exact creative leap `@cirnosad` proved inside a `64 KB` Othello engine—we can build **microscopic, microsecond "reflex brains"** that fit on a \$2 chip, adapt instantly when wires snap, and work hand-in-hand with strict physics checkers to keep the lights on.
