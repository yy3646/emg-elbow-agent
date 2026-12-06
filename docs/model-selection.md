# Model selection and pilot history

The training-only pilot measures whether a model can complete the tool-and-worker execution path. Qualification requires two successful sessions out of three for each model. Keep that rule, the recorded infrastructure outcomes, and predictive evaluation separate when reporting results.

| Pilot | Models and outcomes | Interpretation |
|---|---|---|
| Original | 3.5 Flash 3/3, 3.5 Flash-Lite 0/3 | Lite submitted code, but its predictor attempts failed in the worker. The archived submissions used NumPy-style operations on plain lists or imported unavailable NumPy. |
| v2 | 3.5 Flash 1/3, 4 Neon 0/3 | Five Flash predictor responses ended with `MAX_TOKENS` and no tool call. Each of the three Neon generation requests returned HTTP 429. No Neon code reached the worker. |
| v3 | 3.5 Flash 3/3, 4 Neon 0/3 | Flash qualified after the shared resource amendment. Neon received 15 generation HTTP 429s over 16 dispatches, including 12 infrastructure retries. The one successful Neon response completed the training inspection. No Neon predictor was submitted or executed. The runner classified the Neon arm as infrastructure unavailable. |
| v4 | 3.5 Flash 3/3, 3.8 Flash 3/3 | The experiment owner approved the predetermined fallback after v3. Both models qualified in fresh paired sessions with zero repairs, retries, infrastructure failures, or billing stops. This is the final pair. |

The v2 and v3 Neon outcomes establish that the service rejected requests for the tested project, route, and time windows. They provide no comparative evidence about Neon predictor quality. Google documents HTTP 429 under Standard PayGo as shared-capacity or rate-related resource exhaustion. The exact service-side cause was unavailable from the historical telemetry. [Vertex HTTP 429 guidance](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deploy/error-code-429)

### Presentation wording

> We used a predeclared training-only execution pilot with a two-of-three threshold. Flash-Lite failed in predictor execution. Neon encountered repeated service throttling, including after bounded retries, so we activated the approved 3.8 Flash fallback. Both models passed all three sessions in the final paired pilot under identical fixtures, prompts, resources, and retry rules.

### Archived evidence

Tree fingerprints are SHA-256 digests of the canonical relative-path-to-file-SHA-256 maps.

| Archive | Files | Tree fingerprint |
|---|---:|---|
| `experiment-runs/pilot-vertex` | 37 | `2d464dad5b4345b2fd19d578cbcc88d7ef79a8370c2bfe1c9b717daf681678e6` |
| `experiment-runs/pilot-vertex-v2` | 23 | `ca365ef594a7dbed55ea6116f523557c3bdd7a10f015669613d057bd7feb9082` |
| `experiment-runs/pilot-vertex-v3` | 31 | `19edca014c3d28f91a4223d66232d12357369f340d528cd57d36b9c3ba308005` |
| `experiment-runs/pilot-vertex-v4` | 43 | `eab4305c161f5838c77ca1ef6f445d64e800f4d303ae0e2ee06964284b760e23` |

The v4 qualification report SHA-256 is `901efa8e35a50ce8658568a665fe673356c12ba423434883bb12ba1b75d6e11c`. The observed versions were `gemini-3.5-flash` and `gemini-3.8-flash` throughout v4.

| Pilot | Estimated gross USD |
|---|---:|
| Original | 0.0757695 |
| v2 | 0.106848 |
| v3 | 0.089835 |
| v4 | 0.113058 |
| **Total** | **0.3855105** |

V3 attributed $0.087093 to Flash and $0.002742 to Neon. V4 attributed $0.071217 to 3.5 Flash and $0.041841 to 3.8 Flash at the conservative non-promotional rate. These are usage estimates before any applicable credits. The archives retain session outcomes, frozen manifests, and provider and worker event records.
